# Day 030: Sliding-window object detection with HOG + linear SVM (toy)

**Question:** how far does the classic pre-deep-learning detector (HOG features + linear SVM + image pyramid + non-maximum suppression) get on a simple "find the rings" task with lots of edge-heavy clutter?

**Data:** synthetic grayscale images generated with OpenCV. Training: 6,000 random 32×32 patches (1,500 centred rings, 4,500 negatives with squares, triangles, lines and off-centre / too-small rings). Test: 40 scenes of 192×192 px with 127 rings (radius 10–28 px) and 25 clutter shapes each. Detection: 7-level pyramid, stride 4 px, NMS at IoU 0.3; a hit needs IoU ≥ 0.5.

| Score threshold | Precision | Recall | False positives (40 scenes) |
|---|---|---|---|
| 0.0 | 0.778 | 0.992 | 36 |
| **0.5** | **0.984** | **0.984** | **2** |
| 1.0 | 1.000 | 0.953 | 0 |

AP@0.5 = 0.992. HOG vector: 324 dims; patch-level validation accuracy 0.998; training 1.9 s; detection about 1.0 s per scene on CPU (pure Python loop over windows).

![result](result.png)

**Takeaway:** for a rigid shape with a distinctive edge pattern, HOG + a linear SVM is close to perfect, and the score threshold trades precision for recall cleanly (0.5 gives 98% of both).
The real cost is speed: scanning every window at 7 scales takes about a second for a tiny image, which is exactly what CNN detectors with shared features fixed.

Run: `python main.py`
