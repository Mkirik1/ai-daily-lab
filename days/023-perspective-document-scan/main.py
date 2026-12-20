"""Day 023: Perspective transform - "scan" a document photo (synthetic).

We render a flat A4-like document, photograph it with a random camera tilt
(homography) on a cluttered desk, add uneven light and noise, then try to
recover the flat page:
  1. naive crop      - bounding box of the true page, resized (no perspective fix)
  2. Canny contour   - Canny edges + largest 4-point contour + warpPerspective
  3. Otsu contour    - bright-region mask (Otsu + open/close) + 4-point hull
  4. Otsu + refine   - same, corners re-computed by intersecting lines fitted to the page sides
  5. oracle          - true corners (upper bound)
Quality = mean corner error (px) and similarity of the result to the true page.
"""
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 420, 594            # flat document size (A4 ratio)
PHOTO = (800, 640)         # (width, height) of the "camera photo"
rng = np.random.default_rng(23)


def make_document(r):
    """White page with a title, paragraphs of 'text' and a table."""
    doc = np.full((H, W), 245, np.uint8)
    cv2.putText(doc, "INVOICE #%04d" % r.integers(10000), (30, 60),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, 20, 2, cv2.LINE_AA)
    y = 100
    words = ["sensor", "motor", "line", "batch", "torque", "valve", "pump", "unit"]
    for _ in range(9):
        line = " ".join(r.choice(words, 4))
        cv2.putText(doc, line, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 40, 1, cv2.LINE_AA)
        y += 28
    for i in range(6):                         # simple table
        yy = 370 + i * 30
        cv2.line(doc, (30, yy), (W - 30, yy), 60, 1)
        if i < 5:
            cv2.putText(doc, "item %d   %3d pcs   %5.2f" % (i + 1, r.integers(1, 99), r.uniform(1, 99)),
                        (40, yy + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 30, 1, cv2.LINE_AA)
    return doc


def make_photo(doc, r, tilt, noise):
    """Warp the page into a cluttered photo. Returns photo and true corners."""
    pw, ph = PHOTO
    # background: textured wooden-ish desk + random clutter
    bg = (r.normal(110, 12, (ph, pw)) + 25 * np.sin(np.arange(pw) / r.uniform(8, 20))[None]).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (5, 5), 0)
    for _ in range(6):
        c = (int(r.integers(0, pw)), int(r.integers(0, ph)))
        cv2.circle(bg, c, int(r.integers(15, 60)), float(r.uniform(40, 200)), -1)
    # page corners: centred rectangle, each corner jittered by `tilt` * size
    cx, cy, s = pw / 2, ph / 2, 0.36
    base = np.float32([[cx - s * 0.7 * ph / 1.414 * 1.0, cy - s * ph],
                       [cx + s * 0.7 * ph / 1.414 * 1.0, cy - s * ph],
                       [cx + s * 0.7 * ph / 1.414 * 1.0, cy + s * ph],
                       [cx - s * 0.7 * ph / 1.414 * 1.0, cy + s * ph]])
    jitter = r.uniform(-1, 1, (4, 2)) * tilt * np.float32([pw, ph])
    corners = (base + jitter).astype(np.float32)
    ang = np.deg2rad(r.uniform(-15, 15))       # in-plane rotation
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    corners = ((corners - [cx, cy]) @ R.T + [cx, cy]).astype(np.float32)
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(doc.astype(np.float32), M, (pw, ph))
    mask = cv2.warpPerspective(np.ones_like(doc, np.float32), M, (pw, ph))
    img = bg * (1 - mask) + warped * mask
    # uneven light (vignette + gradient) and sensor noise
    yy, xx = np.mgrid[0:ph, 0:pw]
    light = 0.75 + 0.35 * (xx / pw) * r.uniform(0.5, 1) - 0.25 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (pw ** 2)
    img = img * light + r.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), corners


def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_page(photo):
    """Canny + morphology + largest convex quadrilateral. Returns (corners, contour) or (None, None)."""
    blur = cv2.GaussianBlur(photo, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and cv2.contourArea(approx) > 0.1 * photo.size:
            return order_corners(approx), c
    return None, None


def find_page_otsu(photo):
    """Brightness route: the page is the large bright region. Otsu + open/close, largest blob."""
    blur = cv2.GaussianBlur(photo, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(approx) == 4 and cv2.contourArea(approx) > 0.1 * photo.size:
        return order_corners(approx), c
    return None, None


def refine_corners(corners, contour):
    """Fit a line to the contour points near each side and intersect neighbouring lines."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        t = ((pts - a) @ ab) / (L ** 2)
        dist = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < 6)]    # middle of the side only
        if len(sel) < 10:
            return corners
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):                       # corner i = side (i-1) ∩ side i
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return corners
        t = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t[0] * d1)
    return np.float32(out)


def rectify(photo, corners):
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    return cv2.warpPerspective(photo, cv2.getPerspectiveTransform(corners, dst), (W, H))


def naive_crop(photo, corners_guess):
    x, y, w, h = cv2.boundingRect(corners_guess.astype(np.int32))
    return cv2.resize(photo[max(y, 0):y + h, max(x, 0):x + w], (W, H))


def similarity(a, b):
    """Normalised cross-correlation after mild blur (robust to light differences)."""
    a = cv2.GaussianBlur(a.astype(np.float32), (3, 3), 0).ravel()
    b = cv2.GaussianBlur(b.astype(np.float32), (3, 3), 0).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def corner_err(c, true):
    return float(np.linalg.norm(c - true, axis=1).mean())


# ---------------------------------------------------------------- experiment
levels = [("mild", 0.03, 6), ("medium", 0.07, 12), ("strong", 0.11, 20)]
N = 30
methods = ["Naive crop (no warp)", "Canny contour", "Otsu mask contour",
           "Otsu + line-fit refine", "Oracle corners"]
results = {m: {lv[0]: {"err": [], "sim": [], "ok": []} for lv in levels} for m in methods}
times = {m: [] for m in methods[1:4]}
OK_PX = 3.0                                   # "good scan" threshold on mean corner error
example = None

for name, tilt, noise in levels:
    for k in range(N):
        doc = make_document(rng)
        photo, true = make_photo(doc, rng, tilt, noise)
        t0 = time.perf_counter(); canny, _ = find_page(photo); t1 = time.perf_counter()
        otsu, cnt = find_page_otsu(photo); t2 = time.perf_counter()
        refined = refine_corners(otsu, cnt) if otsu is not None else None; t3 = time.perf_counter()
        times["Canny contour"].append(t1 - t0)
        times["Otsu mask contour"].append(t2 - t1)
        times["Otsu + line-fit refine"].append(t3 - t1)
        cand = {"Naive crop (no warp)": true,      # generous: crop around the TRUE page box
                "Canny contour": canny, "Otsu mask contour": otsu,
                "Otsu + line-fit refine": refined, "Oracle corners": true}
        outs = {}
        for m, c in cand.items():
            r = results[m][name]
            if c is None:                    # detection failed -> counts as a failed scan
                r["err"].append(np.nan); r["sim"].append(0.0); r["ok"].append(0)
                continue
            naive = m.startswith("Naive")
            out = naive_crop(photo, c) if naive else rectify(photo, c)
            outs[m] = out
            r["sim"].append(similarity(out, doc))
            e = np.nan if naive else corner_err(c, true)
            r["err"].append(e); r["ok"].append(int(not naive and e < OK_PX))
        if name == "strong" and example is None and len(outs) == len(methods):
            example = (doc, photo, true, canny, refined, outs)

# ---------------------------------------------------------------- report
print("%-24s" % "Method", *["%-26s" % lv[0] for lv in levels])
for m in methods:
    row = []
    for lv in levels:
        r = results[m][lv[0]]
        e = np.nanmedian(r["err"]) if not np.all(np.isnan(r["err"])) else float("nan")
        row.append("sim %.3f err %5.2f ok %3.0f%%" % (np.mean(r["sim"]), e, 100 * np.mean(r["ok"])))
    print("%-24s" % m, *row)
print("columns: mean NCC similarity, median corner error of detected pages, good scans (< %.0f px)" % OK_PX)
for m, t in times.items():
    print("%s: %.1f ms per photo" % (m, 1000 * np.mean(t)))
for m in methods[1:4]:
    fails = sum(np.isnan(results[m][lv[0]]["err"]).sum() for lv in levels)
    print("%s detection failures: %d / %d" % (m, fails, N * len(levels)))

# ---------------------------------------------------------------- figure
doc, photo, true, found, refined, outs = example   # found = Canny corners
fig = plt.figure(figsize=(15, 8.5))
ax = fig.add_subplot(2, 4, (1, 2))
ax.imshow(photo, cmap="gray"); ax.set_title("Synthetic photo (strong tilt, noise 20)")
for c, col, lab in [(true, "lime", "true"), (found, "red", "Canny"), (refined, "cyan", "Otsu + refine")]:
    p = np.vstack([c, c[:1]])
    ax.plot(p[:, 0], p[:, 1], "-o", color=col, ms=3, lw=1, label=lab)
ax.legend(loc="lower right", fontsize=8); ax.axis("off")
for i, (title, img) in enumerate([("Original page", doc),
                                  ("Naive crop", outs["Naive crop (no warp)"]),
                                  ("Scanned (Otsu + refine)", outs["Otsu + line-fit refine"])]):
    a = fig.add_subplot(2, 4, 3 + (i if i < 2 else 4))
    a.imshow(img, cmap="gray", vmin=0, vmax=255); a.set_title(title); a.axis("off")
# bar chart: similarity by level
a = fig.add_subplot(2, 4, (5, 6))
x = np.arange(len(levels)); wbar = 0.16
for j, m in enumerate(methods):
    a.bar(x + (j - 2) * wbar, [np.mean(results[m][lv[0]]["sim"]) for lv in levels], wbar, label=m)
a.set_xticks(x); a.set_xticklabels([f"{n}\n(tilt {t}, noise {s})" for n, t, s in levels])
a.set_ylabel("similarity to true page (NCC)"); a.set_ylim(0, 1); a.legend(fontsize=8)
a.set_title("Recovered page quality, %d photos per level" % N)
a = fig.add_subplot(2, 4, 8)
for m, col in [("Canny contour", "tab:orange"), ("Otsu mask contour", "tab:green"), ("Otsu + line-fit refine", "tab:red")]:
    e = np.concatenate([results[m][lv[0]]["err"] for lv in levels])
    a.hist(e[~np.isnan(e)], bins=np.linspace(0, 8, 33), alpha=0.5, color=col, label=m)
a.set_xlabel("mean corner error (px)"); a.set_title("Corner accuracy"); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
