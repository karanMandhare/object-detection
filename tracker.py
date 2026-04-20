"""
tracker.py — Multi-Object Tracking with Persistent ID Assignment
=================================================================

Responsibilities:
  1. Accept per-frame detections from detector.py.
  2. Assign UNIQUE, PERSISTENT IDs across the full video.
  3. Handle occlusion via ByteTrack's two-stage match + Kalman filter.
  4. Maintain a 30-frame memory buffer per ID for IOU-based re-identification.
  5. Expose a unified TrackedObject output regardless of which backend is used.

Architecture choice — TWO backends in one file:
  - ByteTrackBackend  : default, fast, CPU-friendly.
  - DeepSORTBackend   : optional, appearance-based, needs GPU for real-time.
  Switching is done via config.TRACKER — zero changes elsewhere.
"""

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from detector import Detection

logger = logging.getLogger(__name__)


# =============================================================================
# Unified output container
# =============================================================================

@dataclass
class TrackedObject:
    """
    One tracked subject in a frame.

    track_id  : Persistent integer, starts at 1, NEVER resets mid-video.
    bbox      : (x1, y1, x2, y2) in pixels.
    conf      : Detection confidence (0 if predicted, not detected).
    cls       : COCO class ID.
    label     : Human-readable class name.
    age       : Frames since this track was first created.
    hits      : Total frames where a detection matched this track.
    is_confirmed: False during the BT_MIN_HITS warm-up period.
    centroid  : (cx, cy) pixel centre.
    speed_px  : Estimated speed in pixels/frame (Euclidean dist from last pos).
    """
    track_id:     int
    bbox:         Tuple[float, float, float, float]
    conf:         float
    cls:          int
    label:        str
    age:          int   = 0
    hits:         int   = 0
    is_confirmed: bool  = True
    centroid:     Tuple[float, float] = (0.0, 0.0)
    speed_px:     float = 0.0

    def __post_init__(self):
        cx = (self.bbox[0] + self.bbox[2]) / 2.0
        cy = (self.bbox[1] + self.bbox[3]) / 2.0
        self.centroid = (cx, cy)


# =============================================================================
# IOU Memory Buffer — shared by both backends
# =============================================================================

class IDMemoryBuffer:
    """
    Stores the last MAX_AGE bounding boxes per track ID.

    Purpose: When a player re-enters the frame after a long occlusion that
    exceeds the tracker's internal MAX_AGE, we attempt to re-link using IOU
    with the last known position. This extends effective occlusion tolerance
    BEYOND the tracker's own limit.

    WHY this is needed:
      ByteTrack kills a track after BT_MAX_AGE (30) frames. If a player is
      behind a wall for 40 frames the tracker assigns a NEW id. Our buffer
      checks whether the new detection at re-entry spatially overlaps the
      last known bbox of a recently-killed track and, if IOU ≥ threshold,
      RESTORES the old ID rather than creating a new one.
    """

    def __init__(self, max_age: int = 30, iou_threshold: float = 0.25):
        self.max_age       = max_age
        self.iou_threshold = iou_threshold

        # {track_id: deque of (frame_idx, x1, y1, x2, y2)}
        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=max_age))

        # Track IDs that were killed; maps old_id → last known bbox + frame
        self._dead_tracks: Dict[int, Tuple[int, np.ndarray]] = {}

    def update(self, frame_idx: int, track_id: int, bbox: Tuple) -> None:
        """Record a detection for an active track."""
        self._history[track_id].append((frame_idx, np.array(bbox, dtype=np.float32)))

    def mark_dead(self, frame_idx: int, track_id: int) -> None:
        """Called when the underlying tracker kills a track."""
        if track_id in self._history and self._history[track_id]:
            last_bbox = self._history[track_id][-1][1]
            self._dead_tracks[track_id] = (frame_idx, last_bbox)

    def try_recover(
        self,
        frame_idx: int,
        new_bbox: Tuple,
        new_track_id: int,
    ) -> Optional[int]:
        """
        Given a brand-new track_id from the tracker, check whether it spatially
        overlaps a recently-dead track. If so, return the OLD id for restoration.

        Returns old_id if a match is found, else None.
        """
        new_arr   = np.array(new_bbox, dtype=np.float32)
        best_iou  = self.iou_threshold
        best_id   = None

        # Prune dead tracks older than max_age frames
        stale = [tid for tid, (f, _) in self._dead_tracks.items()
                 if frame_idx - f > self.max_age]
        for tid in stale:
            del self._dead_tracks[tid]

        for old_id, (dead_frame, old_bbox) in self._dead_tracks.items():
            iou = self._compute_iou(new_arr, old_bbox)
            if iou > best_iou:
                best_iou = iou
                best_id  = old_id

        if best_id is not None:
            logger.debug(
                f"ID recovery: new={new_track_id} → old={best_id} "
                f"(IOU={best_iou:.2f}, gap={frame_idx - self._dead_tracks[best_id][0]} frames)"
            )
            del self._dead_tracks[best_id]
        return best_id

    @staticmethod
    def _compute_iou(a: np.ndarray, b: np.ndarray) -> float:
        """Compute Intersection-over-Union for two [x1,y1,x2,y2] arrays."""
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])

        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter   = inter_w * inter_h

        area_a  = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b  = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union   = area_a + area_b - inter

        return float(inter / union) if union > 1e-6 else 0.0


# =============================================================================
# ByteTrack Backend
# =============================================================================

class ByteTrackBackend:
    """
    Wraps supervision's ByteTracker which implements the ByteTrack algorithm.

    ByteTrack two-stage matching (WHY this beats single-stage trackers):
      Stage 1: Match high-confidence detections (≥ BT_HIGH_THRESH) to existing
               tracks using IOU + Kalman prediction. Most players matched here.
      Stage 2: Match LOW-confidence detections (BT_LOW_THRESH … BT_HIGH_THRESH)
               to tracks that were UNMATCHED in Stage 1. This recovers players
               whose confidence dropped due to occlusion or motion blur WITHOUT
               creating a new ID for them.

    Kalman Filter (built into supervision's ByteTracker):
      - Models each track as a constant-velocity linear system.
      - State vector: [cx, cy, s, r, vx, vy, vs]  (centre, scale, ratio, velocities)
      - Predicts next position every frame, even with no detection.
      - When player is fully occluded (no detection), Kalman keeps the track
        "alive" using predicted motion for up to BT_MAX_AGE frames.
      - On re-detection, measurement update corrects the predicted state.
    """

    def __init__(self):
        try:
            import supervision as sv
        except ImportError:
            raise ImportError(
                "supervision not found. Run: pip install supervision>=0.18.0"
            )

        self.sv = sv

        # ByteTracker configuration
        self.tracker = sv.ByteTrack(
            track_activation_threshold = config.BT_HIGH_THRESH,   # Stage-1 gate
            lost_track_buffer          = config.BT_MAX_AGE,        # Kalman survival frames
            minimum_matching_threshold = config.BT_IOU_THRESH,     # Hungarian IOU gate
            minimum_consecutive_frames = config.BT_MIN_HITS,       # New-track confirmation
        )

        # Memory buffer for cross-gap ID recovery (extends beyond Kalman age)
        self.memory = IDMemoryBuffer(
            max_age       = config.BT_MAX_AGE,
            iou_threshold = 0.25,
        )

        # ID remapping: tracker internal id → stable external id (starts at 1)
        self._id_map:      Dict[int, int] = {}
        self._next_id:     int            = 1

        # Previous centroids for speed estimation {track_id: (cx, cy)}
        self._prev_centres: Dict[int, Tuple[float, float]] = {}

        # Track age and hit counts
        self._age:  Dict[int, int] = defaultdict(int)
        self._hits: Dict[int, int] = defaultdict(int)

        logger.info("ByteTrackBackend initialised.")

    # ── ID management ─────────────────────────────────────────────────────────

    def _get_stable_id(self, raw_id: int, bbox: Tuple, frame_idx: int) -> int:
        """
        Map the tracker's internal (possibly non-monotonic) ID to a
        stable external ID that starts at 1 and NEVER resets.

        Also tries to recover a previously-dead ID via the memory buffer.
        """
        if raw_id in self._id_map:
            return self._id_map[raw_id]

        # New raw_id → try buffer recovery first
        recovered = self.memory.try_recover(frame_idx, bbox, raw_id)
        if recovered is not None:
            stable = recovered
        else:
            stable = self._next_id
            self._next_id += 1

        self._id_map[raw_id] = stable
        return stable

    # ── Main update ───────────────────────────────────────────────────────────

    def update(
        self,
        detections: List[Detection],
        frame: np.ndarray,
        frame_idx: int,
    ) -> List[TrackedObject]:
        """
        Feed frame detections into ByteTracker; return TrackedObject list.

        Args:
            detections : List[Detection] from YOLODetector.detect().
            frame      : Current BGR frame (needed for sv.Detections shape).
            frame_idx  : Monotonic frame counter (for memory buffer).

        Returns:
            List of TrackedObject, one per active confirmed track.
        """
        if not detections:
            # Even with zero detections we must call tracker.update() so
            # Kalman predictions advance and MAX_AGE countdown ticks.
            sv_dets = self.sv.Detections.empty()
        else:
            # Build supervision Detections from our Detection objects.
            # supervision expects xyxy as (N,4) float32.
            xyxy   = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections],
                               dtype=np.float32)
            confs  = np.array([d.conf  for d in detections], dtype=np.float32)
            clsids = np.array([d.cls   for d in detections], dtype=int)

            sv_dets = self.sv.Detections(
                xyxy       = xyxy,
                confidence = confs,
                class_id   = clsids,
            )

        # Run ByteTracker update — returns supervision Detections WITH tracker_id
        tracked_sv = self.tracker.update_with_detections(sv_dets)

        results: List[TrackedObject] = []

        if tracked_sv.tracker_id is None or len(tracked_sv.tracker_id) == 0:
            return results

        for i, raw_id in enumerate(tracked_sv.tracker_id):
            x1, y1, x2, y2 = tracked_sv.xyxy[i].tolist()
            conf   = float(tracked_sv.confidence[i]) if tracked_sv.confidence is not None else 0.0
            cls    = int(tracked_sv.class_id[i])     if tracked_sv.class_id   is not None else 0
            label  = {0: "person", 32: "sports_ball"}.get(cls, f"cls_{cls}")
            bbox   = (x1, y1, x2, y2)

            stable_id = self._get_stable_id(int(raw_id), bbox, frame_idx)

            # Update memory buffer with current bbox
            self.memory.update(frame_idx, stable_id, bbox)

            # Age and hit counters
            self._age[stable_id]  += 1
            self._hits[stable_id] += 1

            # Speed estimation (Euclidean distance from previous centroid)
            cx  = (x1 + x2) / 2.0
            cy  = (y1 + y2) / 2.0
            spd = 0.0
            if stable_id in self._prev_centres:
                px, py = self._prev_centres[stable_id]
                spd    = float(np.hypot(cx - px, cy - py))
            self._prev_centres[stable_id] = (cx, cy)

            results.append(TrackedObject(
                track_id     = stable_id,
                bbox         = bbox,
                conf         = conf,
                cls          = cls,
                label        = label,
                age          = self._age[stable_id],
                hits         = self._hits[stable_id],
                is_confirmed = True,
                speed_px     = spd,
            ))

        return results


# =============================================================================
# DeepSORT Backend
# =============================================================================

class DeepSORTBackend:
    """
    Wraps deep_sort_realtime for appearance-based tracking.

    WHY appearance features help:
      - ByteTrack uses only IOU + Kalman for matching. When two players cross
        at the same location, their IOU drops, and the tracker can swap IDs.
      - DeepSORT extracts a 128-d embedding vector from each detection crop
        using a lightweight ReID CNN. Cosine distance between embeddings is
        combined with Mahalanobis distance (Kalman) for robust matching.
      - This resolves the crossing/swap problem at the cost of speed.

    Requirements: pip install deep-sort-realtime
    """

    def __init__(self):
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError:
            raise ImportError(
                "deep_sort_realtime not found. "
                "Run: pip install deep-sort-realtime"
            )

        self.tracker = DeepSort(
            max_age             = config.DS_MAX_AGE,
            n_init              = config.DS_N_INIT,
            max_cosine_distance = config.DS_MAX_COSINE_DISTANCE,
            nn_budget           = config.DS_NN_BUDGET,
            override_track_class= None,
            embedder            = "mobilenet",   # lightweight; torchreid for accuracy
            half                = False,
            bgr                 = True,          # OpenCV frame is BGR
            embedder_gpu        = False,
        )

        self.memory           = IDMemoryBuffer(max_age=config.DS_MAX_AGE)
        self._id_map:          Dict[int, int]              = {}
        self._next_id:         int                         = 1
        self._prev_centres:    Dict[int, Tuple[float, float]] = {}
        self._age:             Dict[int, int]              = defaultdict(int)
        self._hits:            Dict[int, int]              = defaultdict(int)
        logger.info("DeepSORTBackend initialised.")

    def _get_stable_id(self, raw_id: int, bbox: Tuple, frame_idx: int) -> int:
        if raw_id in self._id_map:
            return self._id_map[raw_id]
        recovered = self.memory.try_recover(frame_idx, bbox, raw_id)
        stable    = recovered if recovered is not None else self._next_id
        if recovered is None:
            self._next_id += 1
        self._id_map[raw_id] = stable
        return stable

    def update(
        self,
        detections: List[Detection],
        frame: np.ndarray,
        frame_idx: int,
    ) -> List[TrackedObject]:
        """Feed detections + frame into DeepSORT; return TrackedObject list."""
        if not detections:
            raw_tracks = self.tracker.update_tracks([], frame=frame)
        else:
            bboxes = [list(d.to_tlwh()) for d in detections]
            confs  = [d.conf for d in detections]
            clss   = [d.cls  for d in detections]
            # DeepSORT expects list of ([x,y,w,h], confidence, class_id) tuples
            det_input = list(zip(bboxes, confs, clss))
            raw_tracks = self.tracker.update_tracks(det_input, frame=frame)

        results: List[TrackedObject] = []

        for trk in raw_tracks:
            if not trk.is_confirmed():
                continue
            ltrb   = trk.to_ltrb()          # [x1, y1, x2, y2]
            x1, y1, x2, y2 = ltrb
            raw_id = trk.track_id
            conf   = trk.det_conf  if trk.det_conf  is not None else 0.0
            cls    = trk.det_class if trk.det_class is not None else 0
            label  = {0: "person", 32: "sports_ball"}.get(cls, f"cls_{cls}")
            bbox   = (float(x1), float(y1), float(x2), float(y2))

            stable_id = self._get_stable_id(int(raw_id), bbox, frame_idx)
            self.memory.update(frame_idx, stable_id, bbox)

            self._age[stable_id]  += 1
            self._hits[stable_id] += 1

            cx  = (x1 + x2) / 2.0
            cy  = (y1 + y2) / 2.0
            spd = 0.0
            if stable_id in self._prev_centres:
                px, py = self._prev_centres[stable_id]
                spd    = float(np.hypot(cx - px, cy - py))
            self._prev_centres[stable_id] = (cx, cy)

            results.append(TrackedObject(
                track_id     = stable_id,
                bbox         = bbox,
                conf         = conf,
                cls          = cls,
                label        = label,
                age          = self._age[stable_id],
                hits         = self._hits[stable_id],
                is_confirmed = True,
                speed_px     = spd,
            ))

        return results


# =============================================================================
# Factory function — single entry point used by main.py
# =============================================================================

def build_tracker() -> "ByteTrackBackend | DeepSORTBackend":
    """
    Instantiate and return the tracker specified in config.TRACKER.

    Usage:
        tracker = build_tracker()
        tracked_objects = tracker.update(detections, frame, frame_idx)
    """
    name = config.TRACKER.lower().strip()
    if name == "bytetrack":
        return ByteTrackBackend()
    elif name == "deepsort":
        return DeepSORTBackend()
    else:
        raise ValueError(
            f"Unknown tracker '{config.TRACKER}'. "
            "Choose 'bytetrack' or 'deepsort' in config.py."
        )
