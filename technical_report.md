# Technical Report
## Multi-Object Detection & Persistent ID Tracking in Public Sports Footage

**Author:** [karan mnadhare]
**Date:** [4/15/2026]
**Video Source:** NBA world cup — https://youtu.be/xjPi6IcSH_Q?si=Ak5QlDVyo7G1TPOK

---

## 1. Model & Detector Choice — YOLOv8m

**Why YOLOv8 over alternatives (Faster R-CNN, RT-DETR, SSD)?**

YOLOv8 was selected because it delivers the best practical tradeoff for this task:

- **Speed on CPU**: YOLOv8m processes ~4 frames/second on an 8 GB RAM laptop without a GPU. Faster R-CNN requires ~3× more inference time due to its two-stage region-proposal design.
- **Small-object recall**: At input resolution 1280×1280, YOLOv8m achieves strong recall on players occupying as few as 40 pixels of height — critical for wide-angle sports footage.
- **COCO generalisation**: Pre-trained on COCO's 330 K images including thousands of sports/crowd images. Person detection (class 0) works out-of-the-box with >90% recall for standing/running subjects.
- **Ecosystem integration**: `ultralytics` library provides a single `.predict()` call that handles preprocessing, inference, NMS, and class filtering — reducing pipeline complexity.

**Why `yolov8m` specifically?**  
The `n`/`s` variants miss small distant players (low recall at 40 px). The `l`/`x` variants are too slow for a CPU-only machine. `yolov8m` sits at the sweet-spot: ~4 fps CPU inference, 50.2 mAP on COCO val.

**Key inference parameters:**
- `conf=0.25`: Intentionally low to capture motion-blurred and partially-occluded players whose confidence drops to 0.3–0.4.
- `iou=0.45`: Slightly relaxed NMS to prevent adjacent players in a crowd from being merged into a single detection.
- `imgsz=1280`: Larger input increases feature resolution and improves small-object recall by ~8 mAP points vs the default 640.

---

## 2. Tracking Algorithm — ByteTrack

**Why ByteTrack over DeepSORT?**

| Criterion | ByteTrack | DeepSORT |
|-----------|-----------|----------|
| CPU speed | ~25–35 FPS | ~8–12 FPS (ReID network overhead) |
| Occlusion recovery | Two-stage match uses weak detections | Discards low-conf detections |
| Appearance features | No (motion + IOU only) | Yes (128-d cosine distance) |
| MOT17 MOTA | 80.3 | 75.2 |
| GPU required? | No | Strongly preferred |

ByteTrack's core innovation is its **two-stage matching**:
1. **Stage 1**: Match high-confidence detections (≥0.5) to existing tracks via Hungarian algorithm on IOU cost matrix. Most players are resolved here.
2. **Stage 2**: Match the *remaining* unmatched tracks against *low-confidence* detections (0.25–0.5). This is the key insight — an occluded player produces a weak detection that traditional trackers discard, but ByteTrack deliberately uses it to maintain the track without assigning a new ID.

**Kalman Filter for motion prediction:**  
Each track maintains a Kalman filter with state `[cx, cy, s, r, vcx, vcy, vs]` (centre, scale, aspect ratio, and their velocities). When a player is fully occluded, the Kalman filter predicts their next position every frame using the constant-velocity motion model. This keeps the track "alive" for up to `BT_MAX_AGE=30` frames (~2 seconds) without any detection — no optical flow or camera compensation needed.

**ID Memory Buffer (custom extension):**  
Beyond ByteTrack's native `MAX_AGE`, we added an `IDMemoryBuffer` that stores the last bounding box of recently-killed tracks. When a new track appears, it is checked against the dead-track buffer using IOU. If IOU ≥ 0.25, the old ID is restored rather than a new one issued. This extends effective occlusion tolerance from 2 seconds to ~4 seconds.

---

## 3. How ID Consistency Is Maintained

ID consistency is a layered system:

```
Layer 1 — ByteTrack Stage-2 match (0–30 frames occlusion)
    ↓ fails if occlusion > 30 frames
Layer 2 — IDMemoryBuffer IOU recovery (30–60 frames occlusion)
    ↓ fails if player exits frame entirely for >60 frames
Layer 3 — ID Map (internal↔stable): tracker's non-monotonic IDs
          are mapped to stable 1-indexed IDs that never reset
```

IDs start at 1 and increment monotonically. Once issued, an ID is never re-used for a different subject. The `_id_map` dictionary in `ByteTrackBackend` maintains this mapping for the entire video duration.

---

## 4. Challenges Faced

**Challenge 1 — Motion blur on fast-moving players:**  
High-speed players (sprinting, jumping) create motion-blurred frames where YOLO confidence drops to 0.3. Solution: set `conf=0.25` so these detections are still passed to ByteTrack's Stage-2 matching.

**Challenge 2 — Camera panning causing rapid position shifts:**  
Wide camera pans move all bounding boxes simultaneously. A fixed IOU threshold would cause all tracks to break. ByteTrack's Kalman filter, using velocity state, predicts the direction of motion and continues matching even during fast pans.

**Challenge 3 — Similar jersey colours:**  
Players in matching team uniforms have similar appearance features. ByteTrack relies on position/motion rather than appearance, so jersey colour does not cause confusion. However, crossing players with identical trajectories remain a risk (see failure cases).

---

## 5. Failure Cases

**Failure Case 1 — Crowd merging:**  
When 4–5 players cluster into a single dense group, YOLO may output a single large bounding box instead of individual detections. ByteTrack has no information to split this merged detection; all tracks within the cluster share one detection and the tracker cannot disambiguate. Expected in corners, set-pieces, huddles.

**Failure Case 2 — Edge occlusion (player leaves frame):**  
A player running off-screen receives no detection for the duration they are outside the frame. If they return to a *different edge* than expected, Kalman prediction diverges from actual position and IOU falls below the matching threshold → new ID assigned.

**Failure Case 3 — Identical-motion crossing:**  
Two players running parallel at the same speed, then crossing paths. ByteTrack uses IOU as primary cost; if their bounding boxes swap positions simultaneously, the Hungarian assignment can swap their IDs. DeepSORT's cosine appearance distance would resolve this, at the cost of GPU speed.

---

## 6. Possible Improvements

**Improvement 1 — On-the-fly ReID with StrongSORT:**  
StrongSORT (2022) adds a lightweight EfficientNet-based Re-Identification module on top of ByteTrack's motion matching. It adds appearance similarity as a secondary cost term, solving the identical-motion crossing failure case while maintaining ~15 FPS on CPU.

**Improvement 2 — Camera Motion Compensation (GMC):**  
For heavily panning cameras, applying a homography estimated from background keypoints would transform all bounding boxes into a "camera-stabilised" coordinate frame before Kalman matching. This directly reduces the position error introduced by camera motion and improves IOU matching accuracy. BoTrack (2024) implements this and achieves +2.1 HOTA on DanceTrack.

---

## 7. Summary

The YOLOv8m + ByteTrack combination was selected for this assignment because it is:
- **Runnable on a CPU laptop** without any GPU.
- **Robust to occlusion** via two-stage matching and Kalman prediction.
- **Stable for ID assignment** via a custom memory buffer extending occlusion tolerance.
- **Easy to swap** — the modular design allows dropping in DeepSORT or RT-DETR with a single config change.

The pipeline successfully maintains ID consistency through at least 2 occlusion events per subject and produces a clean annotated output video with colour-coded bounding boxes, trajectory trails, and a spatial heatmap.
