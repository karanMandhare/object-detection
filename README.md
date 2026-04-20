# 🏃 Multi-Object Detection & Persistent ID Tracking
### Sports Video Analysis Pipeline — YOLOv8 + ByteTrack

---

## Overview

This pipeline detects **all moving subjects** in a public sports video and assigns each a **unique, persistent ID** that survives occlusion, camera motion, motion blur, and scale changes.

| Component | Choice | Why |
|-----------|--------|-----|
| Detector | YOLOv8m (COCO) | Best speed/accuracy tradeoff on CPU; strong recall for 40–80 px players |
| Tracker | ByteTrack | Two-stage matching recovers occluded players; no GPU needed |
| Framework | Python 3.9+, OpenCV, supervision, ultralytics | All pip-installable, well-maintained |

---

## Recommended Source Videos

Pick **one** and set it as `VIDEO_SOURCE` in `config.py` or pass via `--video`:

| # | Sport | URL | Why Good |
|---|-------|-----|----------|
| 1 | ⚽ Football (FIFA 2022) | `https://www.youtube.com/watch?v=bl_aMtONtI0` | Dense crowd, fast pans, heavy occlusion |
| 2 | 🏀 Basketball (NBA 2023) | `https://www.youtube.com/watch?v=LN6EuNqxOwI` | Crossing players, zoom changes, 10 subjects |
| 3 | 🏃 Marathon (London 2023) | `https://www.youtube.com/watch?v=vSFqcBMkiH8` | Tightly packed runners, similar kits, extreme occlusion |

---

## Installation

### 1. Clone / unzip the project
```bash
git clone <your-repo-url>
cd sports_tracker
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU users** (optional, for ~5× speed): install PyTorch with CUDA first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt
> ```

### 4. Install yt-dlp (video downloader)
```bash
pip install yt-dlp
# macOS alternative:
brew install yt-dlp
```

---

## How to Run

### Quickstart (uses URL from config.py)
```bash
python main.py
```

### Full CLI — YouTube URL
```bash
python main.py \
  --video "https://www.youtube.com/watch?v=bl_aMtONtI0" \
  --conf 0.25 \
  --tracker bytetrack \
  --skip 2 \
  --device auto
```

### Local file
```bash
python main.py --video /path/to/my_match.mp4 --conf 0.30
```

### All CLI options
```
--video       YouTube URL or local path         [default: config.VIDEO_SOURCE]
--output      Output .mp4 path                  [default: output/output_annotated.mp4]
--conf        YOLO confidence threshold          [default: 0.25]
--tracker     bytetrack | deepsort              [default: bytetrack]
--skip        Process every Nth frame            [default: 2]
--device      auto | cpu | cuda | mps           [default: auto]
--max-frames  Stop after N frames (0=full)      [default: 0]
```

### Switch to DeepSORT (requires GPU for real-time speed)
```bash
# 1. Uncomment deep-sort-realtime in requirements.txt, then:
pip install deep-sort-realtime
# 2. Run:
python main.py --tracker deepsort --device cuda
```

---

## Output Files

| File | Description |
|------|-------------|
| `output/output_annotated.mp4` | Annotated video with bounding boxes + IDs |
| `output/tracking_log.csv` | Per-frame CSV: frame_idx, track_id, bbox, conf, speed |
| `output/heatmap.png` | Spatial heatmap of all player positions |
| `output/object_count_over_time.png` | Active track count per frame |

---

## Project Structure

```
sports_tracker/
├── config.py          ← All hyperparameters (change video URL here)
├── detector.py        ← YOLOv8 inference + detection filtering
├── tracker.py         ← ByteTrack / DeepSORT backends + ID memory buffer
├── annotator.py       ← Bounding boxes, labels, trajectories, heatmap
├── main.py            ← Pipeline orchestrator + CLI
├── requirements.txt
├── README.md
└── output/            ← Generated at runtime
    ├── output_annotated.mp4
    ├── tracking_log.csv
    ├── heatmap.png
    └── object_count_over_time.png
```

---

## Assumptions

1. Video contains **at least 3 visible people** in the first frame.
2. Subjects move **continuously** with max ~50 px displacement per frame at native FPS.
3. Video is **publicly accessible** and downloadable via yt-dlp.
4. Host machine has **≥ 8 GB RAM**; GPU optional.
5. Subjects are **≥ 15 px tall** in the frame (minimum trackable size).
6. COCO-pretrained YOLOv8 generalises to the sport without fine-tuning.

---

## Limitations

| Limitation | Impact | Workaround |
|------------|--------|------------|
| Severe lighting changes (stadium floodlights flickering) | YOLO confidence drops → ID gaps | Lower `--conf` to 0.20 |
| Subjects shorter than 15 px | Not tracked at all | Increase `INFERENCE_IMG_SIZE` to 1280 |
| Occlusion > 2 seconds (>30 frames) | New ID assigned | Increase `BT_MAX_AGE` |
| Two players with identical trajectory | ByteTrack may swap IDs | Switch to `--tracker deepsort` |
| Heavy camera shake / zoom | Bounding boxes jump; Kalman may diverge | Reduce `--skip` to 1 |
| Night / low-light footage | Detection degrades | Use fine-tuned model |

---

## How ID Consistency Works

```
Frame N:   Player visible → YOLO detects → ByteTrack matches → ID:05
Frame N+1: Player partially hidden → low-conf detection (0.32) →
           ByteTrack Stage-2 match recovers → still ID:05
Frame N+10: Player fully occluded → Kalman predicts position →
            no detection needed → ID:05 kept "alive"
Frame N+25: Player re-appears → Kalman measurement update →
            spatial match via IOU → ID:05 restored ✓
Frame N+35: Track killed (>30 frames gone) → player reappears →
            IDMemoryBuffer IOU check → old ID:05 restored ✓
```

---

## Screenshots to Capture

1. **Frame ~120** — Two players overlapping with distinct IDs (e.g., ID:03 and ID:07). Shows occlusion-handling.
2. **Frame ~300** — Wide camera shot showing 7–8 simultaneous bounding boxes with unique colours.
3. **Frame ~450** — Player who was occluded for 15+ frames reappears with the SAME ID as before.

---

## Performance

| Hardware | Model | FPS (approx.) |
|----------|-------|---------------|
| CPU only (8 GB RAM) | yolov8m, skip=2 | 3–5 FPS |
| CPU only (8 GB RAM) | yolov8n, skip=2 | 7–10 FPS |
| NVIDIA GPU (8 GB VRAM) | yolov8m | 25–40 FPS |

Processing a 2-minute / 720p video on CPU takes approximately **8–15 minutes**.
