"""
annotator.py — Visual Annotation Module
=========================================

Responsibilities:
  1. Draw bounding boxes and persistent ID labels on each frame.
  2. Render colour-coded trajectory trails per track.
  3. Show debug overlay (frame number, active track count, FPS).
  4. Optionally display speed estimates next to labels.
  5. Accumulate heatmap data for post-processing.

WHY a separate annotator:
  - Pure visualisation: zero tracking or detection logic here.
  - Easy to swap annotation style (e.g., filled box vs outline) without
    touching the pipeline.
  - Heatmap accumulation lives here because it's a display-layer concern.
"""

import colorsys
import logging
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from tracker import TrackedObject

logger = logging.getLogger(__name__)


# =============================================================================
# Colour utilities
# =============================================================================

def id_to_bgr(track_id: int) -> Tuple[int, int, int]:
    """
    Deterministically map a track ID to a visually distinct BGR colour.

    WHY hue-based mapping:
      - Sequential IDs get maximally-separated hues (golden ratio increment).
      - Same ID → identical colour on every run, every frame.
      - High saturation + value → colours visible against grass, court, road.
    """
    # Golden-ratio hue spacing ensures consecutive IDs have distinct colours.
    hue   = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))   # BGR order for OpenCV


# =============================================================================
# Trajectory store
# =============================================================================

class TrajectoryStore:
    """
    Circular buffer of centroid positions per track ID.

    Stores the last TRAJECTORY_LENGTH (cx, cy) positions.
    Old positions are automatically dropped (deque maxlen).
    """

    def __init__(self, maxlen: int = 45):
        self.maxlen = maxlen
        # {track_id: deque of (cx, cy)}
        self._trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=maxlen))

    def add(self, track_id: int, centroid: Tuple[float, float]) -> None:
        self._trails[track_id].append(centroid)

    def get(self, track_id: int) -> List[Tuple[float, float]]:
        return list(self._trails[track_id])

    def all_ids(self) -> List[int]:
        return list(self._trails.keys())


# =============================================================================
# Main Annotator class
# =============================================================================

class Annotator:
    """
    Draws all visual elements onto a copy of the current frame.

    Call order every frame:
        frame_out = annotator.annotate(frame, tracked_objects, frame_idx, fps)
    """

    def __init__(self):
        self.trajectories   = TrajectoryStore(maxlen=config.TRAJECTORY_LENGTH)
        self.heatmap_acc:   Optional[np.ndarray] = None   # accumulated float heatmap
        self._fps_buffer:   deque = deque(maxlen=30)       # rolling FPS window
        self._last_ts:      float = time.time()

        logger.info("Annotator initialised.")

    # ── Public entry point ────────────────────────────────────────────────────

    def annotate(
        self,
        frame:           np.ndarray,
        tracked_objects: List[TrackedObject],
        frame_idx:       int,
        fps:             float = 0.0,
    ) -> np.ndarray:
        """
        Draw all annotations onto the frame and return the annotated copy.

        Args:
            frame           : Original BGR frame (not modified in-place).
            tracked_objects : List of TrackedObject from tracker.update().
            frame_idx       : Current frame index (for debug overlay).
            fps             : Processing FPS (for debug overlay).

        Returns:
            Annotated BGR frame as a new numpy array.
        """
        # Work on a copy — never modify the original frame.
        out = frame.copy()
        h, w = out.shape[:2]

        # Initialise heatmap accumulator on first call (float32, same HxW).
        if self.heatmap_acc is None:
            self.heatmap_acc = np.zeros((h, w), dtype=np.float32)

        # ── Update trajectory store ───────────────────────────────────────────
        for obj in tracked_objects:
            self.trajectories.add(obj.track_id, obj.centroid)
            # Accumulate heatmap: add a Gaussian blob at centroid position.
            self._accumulate_heatmap(obj.centroid, h, w)

        # ── Draw trajectories FIRST (so boxes/labels render on top) ──────────
        if config.DRAW_TRAJECTORY:
            out = self._draw_trajectories(out, tracked_objects)

        # ── Draw bounding boxes + labels ──────────────────────────────────────
        for obj in tracked_objects:
            out = self._draw_box_and_label(out, obj)

        # ── Debug overlay (top-left corner) ───────────────────────────────────
        if config.DEBUG_OVERLAY:
            out = self._draw_debug_overlay(out, frame_idx, len(tracked_objects), fps)

        return out

    # ── Drawing helpers ───────────────────────────────────────────────────────

    def _draw_box_and_label(
        self,
        frame: np.ndarray,
        obj:   TrackedObject,
    ) -> np.ndarray:
        """
        Draw a coloured bounding box and an ID label above it.

        Label format:  "ID:03  person  0.82  12px/f"
        WHY include speed: gives reviewer immediate visual confirmation that
        the speed estimate is plausible (e.g., ~8-20 px/frame for a player).
        """
        x1, y1, x2, y2 = [int(v) for v in obj.bbox]
        color = id_to_bgr(obj.track_id) if config.USE_ID_COLORS else (0, 255, 0)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)

        # Label text
        parts = [f"ID:{obj.track_id:02d}", obj.label, f"{obj.conf:.2f}"]
        if config.SHOW_SPEED:
            parts.append(f"{obj.speed_px:.0f}px/f")
        label_text = "  ".join(parts)

        # Measure text for background rectangle sizing
        (tw, th), baseline = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            config.LABEL_FONT_SCALE,
            config.LABEL_THICKNESS,
        )

        # Background filled rectangle for readability
        label_y = max(y1 - 4, th + 4)
        cv2.rectangle(
            frame,
            (x1, label_y - th - baseline - 2),
            (x1 + tw + 4, label_y + baseline),
            color,
            cv2.FILLED,
        )

        # White text on coloured background
        cv2.putText(
            frame,
            label_text,
            (x1 + 2, label_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.LABEL_FONT_SCALE,
            (255, 255, 255),
            config.LABEL_THICKNESS,
            cv2.LINE_AA,
        )

        # Small centroid dot
        cx, cy = int(obj.centroid[0]), int(obj.centroid[1])
        cv2.circle(frame, (cx, cy), 3, color, -1)

        return frame

    def _draw_trajectories(
        self,
        frame:           np.ndarray,
        tracked_objects: List[TrackedObject],
    ) -> np.ndarray:
        """
        Draw polyline trails for every currently-active tracked object.

        Visual design:
          - Trail colour matches bounding-box colour (same id_to_bgr mapping).
          - Line thickness tapers from 1 (oldest) to 3 (newest) to give a
            motion-direction cue at a glance.
          - Only active objects' trails are drawn each frame; inactive tracks
            (just left the frame) keep their history but are not drawn until
            they return.
        """
        active_ids = {obj.track_id for obj in tracked_objects}

        for tid in active_ids:
            pts = self.trajectories.get(tid)
            if len(pts) < 2:
                continue

            color = id_to_bgr(tid) if config.USE_ID_COLORS else (200, 200, 200)
            n     = len(pts)

            for i in range(1, n):
                # Taper: older segments are thinner and slightly transparent-looking.
                thickness = max(1, int(config.BOX_THICKNESS * i / n))
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]),     int(pts[i][1]))
                cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

        return frame

    def _draw_debug_overlay(
        self,
        frame:      np.ndarray,
        frame_idx:  int,
        n_tracks:   int,
        fps:        float,
    ) -> np.ndarray:
        """
        Draw a semi-transparent info box in the top-left corner.

        Shows: frame number, active tracks, processing FPS.
        WHY semi-transparent: doesn't obscure play action but stays readable.
        """
        overlay = frame.copy()

        lines = [
            f"Frame : {frame_idx:05d}",
            f"Tracks: {n_tracks:03d}",
            f"FPS   : {fps:5.1f}",
        ]

        line_h = 22
        box_h  = len(lines) * line_h + 10
        box_w  = 180

        cv2.rectangle(overlay, (5, 5), (box_w, box_h), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        for i, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (12, 22 + i * line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 180),
                1,
                cv2.LINE_AA,
            )

        return frame

    # ── Heatmap helpers ───────────────────────────────────────────────────────

    def _accumulate_heatmap(
        self,
        centroid: Tuple[float, float],
        h: int,
        w: int,
        sigma: int = 20,
    ) -> None:
        """
        Add a Gaussian "blob" at the player's centroid to the accumulator.

        WHY Gaussian instead of single pixel:
          One pixel per frame would be invisible. A Gaussian blob with
          sigma≈20 px creates a smooth density map that clearly shows
          which pitch zones see the most activity.
        """
        cx, cy = int(centroid[0]), int(centroid[1])
        if not (0 <= cx < w and 0 <= cy < h):
            return

        # Create a small Gaussian kernel centred on (cx, cy).
        ksize  = sigma * 6 + 1   # 6σ covers 99.7 % of Gaussian mass
        kernel = cv2.getGaussianKernel(ksize, sigma)
        kernel = kernel @ kernel.T     # 2-D Gaussian

        # Compute ROI bounds (clamp to frame edges)
        half  = ksize // 2
        x1    = max(0, cx - half);   x2 = min(w, cx + half + 1)
        y1    = max(0, cy - half);   y2 = min(h, cy + half + 1)

        # Corresponding kernel slice
        kx1 = half - (cx - x1);  kx2 = kx1 + (x2 - x1)
        ky1 = half - (cy - y1);  ky2 = ky1 + (y2 - y1)

        self.heatmap_acc[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]

    def get_heatmap_image(self) -> Optional[np.ndarray]:
        """
        Normalise accumulated heatmap to [0,255] and apply JET colormap.

        Returns BGR image ready for cv2.imwrite(), or None if empty.
        """
        if self.heatmap_acc is None or self.heatmap_acc.max() == 0:
            return None

        normalised = cv2.normalize(
            self.heatmap_acc, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        return cv2.applyColorMap(normalised, cv2.COLORMAP_JET)
