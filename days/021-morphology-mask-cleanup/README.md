# Day 021: Morphological operations for cleaning a binary mask

**Question:** a thresholded mask is full of specks and holes. Which morphology recipe cleans it best, and when does cleaning start to erase real parts?

**Data:** generated "parts on a conveyor" scenes (400×300) with an exact ground-truth mask: 8 round, square and elongated parts plus one thin L-shaped bracket (4 px wide).
The grey image gets uneven lighting, Gaussian sensor noise (std 25 / 45 / 65), bright dust on the belt and dark pits on the parts, then Otsu thresholding gives the dirty mask.
Means over 5 scenes per noise level; elliptical kernel 5×5, area filter 150 px.

| Method | IoU (noise 25) | IoU (noise 45) | IoU (noise 65) | Object count error | Thin bracket kept |
|---|---|---|---|---|---|
| Raw Otsu mask | 0.915 | 0.813 | 0.475 | 1010.2 | 0.96 |
| Median 5×5 | 0.940 | 0.922 | 0.777 | 94.1 | 0.96 |
| Opening | 0.936 | 0.906 | 0.872 | 19.7 | 0.89 |
| Closing | 0.915 | 0.800 | 0.345 | 505.3 | 0.98 |
| Open → close | 0.937 | 0.916 | 0.889 | 18.3 | 0.90 |
| **Open → close + area filter + hole fill** | **0.967** | **0.945** | **0.924** | **0.0** | 0.85 |

Kernel size for the full pipeline (noise 45):

| Kernel | 3 | 5 | 7 | 9 | 11 | 15 |
|---|---|---|---|---|---|---|
| IoU | 0.956 | 0.945 | 0.902 | 0.873 | 0.812 | 0.707 |
| Object count error | 0.2 | 0.0 | 1.0 | 1.0 | 0.8 | 1.2 |
| Thin bracket kept | 0.94 | 0.84 | 0.00 | 0.00 | 0.00 | 0.00 |

![result](result.png)

**Takeaway:** order matters: opening first removes the specks, closing then fills small pits, and a connected-component area filter removes the dust that survives, giving the exact part count at every noise level (IoU 0.924 even at noise 65, where closing alone falls to 0.345).
Keep the kernel smaller than the thinnest real structure: at 7×7 the 4 px bracket disappears completely, while the IoU drops by only 0.04, so a single global score can hide a lost part.

Run: `python main.py` (under 1 s on CPU)
