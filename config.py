"""
config.py — Central Configuration for Multi-Object Detection & Tracking Pipeline
=================================================================================

WHY A SEPARATE CONFIG FILE:
  - Single source of truth for ALL hyperparameters
  - Tune experiments without touching logic files
  - Enables reproducibility: share this file = share exact experiment settings
  - CLI args in main.py can override these defaults, giving flexibility
"""

from typing import List

# =============================================================================
# ── 3 RECOMMENDED PUBLIC YOUTUBE VIDEOS ──────────────────────────────────────
#
#  OPTION 1 — FIFA World Cup 2022 Highlight  [FOOTBALL]  ~2 min, 8+ players
#    URL : https://www.youtube.com/watch?v=bl_aMtONtI0
#    WHY : Dense crowd scenes, fast camera pans, heavy occlusion between players,
#          clear jersey colours to verify ID-consistency visually.
#
#  OPTION 2 — NBA Playoff Highlights 2023  [BASKETBALL]  ~2 min, 10 players
#    URL : https://www.youtube.com/watch?v=LN6EuNqxOwI
#    WHY : Constant player crossing, zoom-in/out = scale changes, ball-tracking
#          test, well-lit indoor court = strong detection baseline.
#
#  OPTION 3 — London Marathon 2023 Elite  [MARATHON]  ~2 min, 10+ runners
#    URL : https://www.youtube.com/watch?v=vSFqcBMkiH8
#    WHY : Tightly-packed runners → extreme occlusion test; camera tracks leaders
#          then pans wide = scale + motion challenge; similar kits → appearance
#          ambiguity stress-test for the tracker.
#
#  HOW TO SWITCH: change VIDEO_SOURCE below. yt-dlp in main.py handles download.
# =============================================================================

# --- To use your own local video file ---
# 1. Place your video (e.g., "my_video.mp4") in the main project folder.
# 2. Change the line below to match your filename.
VIDEO_SOURCE: str = "https://youtu.be/xjPi6IcSH_Q?si=Ak5QlDVyo7G1TPOK"   # ← CHANGE ME

OUTPUT_PATH:   str  = "output/output_annotated.mp4"
TRACKING_CSV:  str  = "output/tracking_log.csv"

# Process every Nth frame for speed on CPU-only machines.
# WHY 2: halves CPU load; ByteTrack's Kalman filter interpolates skipped frames
# so IDs stay stable even though we never "see" odd-numbered frames.
FRAME_SKIP: int = 2

# =============================================================================
# DETECTION — YOLOv8
# =============================================================================

# Using yolo11m (Medium) for the ultimate "sweet spot" between speed and accuracy.
# It is significantly faster than 'x' (Extra Large) while maintaining much higher
# accuracy and small-object recall than 'n' (Nano).
YOLO_MODEL: str = "runs/detect/train/weights/best.pt"

# WHY 0.25 (intentionally LOW):
#   Motion blur + partial occlusion drops player confidence to 0.3–0.4.
#   ByteTrack uses a TWO-STAGE match: high-conf first, then low-conf (0.25–0.5)
#   to RECOVER tracks that went "weak". We NEED those low-conf detections.
CONFIDENCE_THRESHOLD: float = 0.25

# WHY 0.45 for NMS IOU:
#   Adjacent players in a crowd can have >0.5 bbox overlap; 0.45 prevents
#   them being merged into a single detection by non-max suppression.
IOU_THRESHOLD: float = 0.45

# COCO class IDs to keep. 0=person, 32=sports ball. Everything else discarded.
TARGET_CLASSES: List[int] = [0, 32]

# WHY 960 (Balanced):
#   Sports cameras capture full pitch/court → players appear small (30–60 px).
#   1280 gives max accuracy but is slow. 640 is fast but misses small players.
#   960 provides an excellent middle-ground for both speed and accuracy.
INFERENCE_IMG_SIZE: int = 960

# "auto" picks CUDA > MPS > CPU automatically.
DEVICE: str = "auto"

# =============================================================================
# TRACKING
# =============================================================================

# ── TRACKER CHOICE ────────────────────────────────────────────────────────────
#
#  WHY ByteTrack is the DEFAULT:
#   • Speed     : ~25-35 FPS on CPU. DeepSORT needs a ReID network → cuts speed
#                 to ~8-12 FPS on CPU. Not usable on a laptop without GPU.
#   • Recall    : ByteTrack's two-stage matching uses BOTH high- and
#                 low-confidence detections. Occluded/blurry players produce
#                 weak detections (0.25–0.5 conf) that DeepSORT discards but
#                 ByteTrack deliberately uses to maintain track continuity.
#   • Kalman    : Built-in Kalman filter predicts each player's position during
#                 occlusion — no detection needed for up to BT_MAX_AGE frames.
#   • Benchmark : 80.3 MOTA on MOT17; top performer on crowded MOT20.
#
#  WHY pick DeepSORT instead (set TRACKER = "deepsort"):
#   • You have a GPU (ReID network becomes fast)
#   • Two players with nearly identical motion (same direction, same speed) →
#     ByteTrack can confuse them; DeepSORT's cosine appearance distance fixes this.
# ─────────────────────────────────────────────────────────────────────────────
TRACKER: str = "bytetrack"

# ── ByteTrack parameters ──────────────────────────────────────────────────────

# Stage-1 gate: detections ≥ this are matched first (high certainty).
BT_HIGH_THRESH: float = 0.5

# Stage-2 gate: detections in [LOW, HIGH) recover lost tracks. Equals
# CONFIDENCE_THRESHOLD so no detections are wasted.
BT_LOW_THRESH:  float = 0.25

# Frames a track survives WITHOUT any match before being killed.
# WHY 30: at ~15 eff-FPS (30 fps ÷ FRAME_SKIP 2), 30 frames ≈ 2 seconds.
# Player hidden ≤ 2 s behind a group re-emerges with ORIGINAL ID intact.
BT_MAX_AGE:     int   = 30

# Frames a new tracklet must survive before getting a confirmed ID.
# WHY 3: stops one-frame ghost detections (shadow, crowd sign) stealing IDs.
BT_MIN_HITS:    int   = 3

BT_IOU_THRESH:  float = 0.3

# ── DeepSORT parameters (only used when TRACKER = "deepsort") ─────────────────

# WHY 0.4: DeepSORT paper recommendation. Players in same-colour jerseys still
# get distinct IDs as long as their trajectories diverge slightly.
DS_MAX_COSINE_DISTANCE: float = 0.4
DS_NN_BUDGET:           int   = 100
DS_MAX_AGE:             int   = 30
DS_N_INIT:              int   = 3

# =============================================================================
# ANNOTATION & TRAJECTORY
# =============================================================================

DRAW_TRAJECTORY:    bool  = True
# WHY 45: ~3 s of history at 15 eff-FPS. Long enough to see play patterns
# without turning the whole frame into a spaghetti mess.
TRAJECTORY_LENGTH:  int   = 45

BOX_THICKNESS:      int   = 2
LABEL_FONT_SCALE:   float = 0.65
LABEL_THICKNESS:    int   = 2

# Each track ID gets a deterministic unique BGR colour (hash of ID).
# Same ID → same colour across the ENTIRE video. Visually verifiable.
USE_ID_COLORS:  bool = True
DEBUG_OVERLAY:  bool = True    # frame counter + active track count top-left

# =============================================================================
# OPTIONAL ENHANCEMENTS
# =============================================================================

SAVE_HEATMAP:    bool = True
HEATMAP_PATH:    str  = "output/heatmap.png"

SAVE_COUNT_PLOT: bool = True
COUNT_PLOT_PATH: str  = "output/object_count_over_time.png"

SHOW_SPEED:      bool = True   # pixels/frame next to each ID label

# =============================================================================
# SAFETY / VALIDATION
# =============================================================================

# WHY 15 px: below this a person-shaped blob is indistinguishable noise;
# tracking it produces unstable IDs and pollutes the output video.
MIN_BOX_HEIGHT:       int = 15

# Sanity-check upper bound: max expected player displacement per frame.
MAX_DISPLACEMENT_PX:  int = 50
