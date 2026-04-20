"""
detector.py — YOLOv8 Detection Module
======================================

Responsibilities:
  1. Load and warm-up the YOLOv8 model ONCE at startup (expensive).
  2. Accept a raw BGR frame (numpy array) and return clean detections.
  3. Filter by class, confidence, and minimum box height.
  4. Return detections in a format that BOTH ByteTrack and DeepSORT can consume.

WHY keep detection separate from tracking:
  - Swap YOLO for RT-DETR or any other detector by changing only THIS file.
  - Unit-testable in isolation (feed a still image, check bboxes).
  - Profiling shows detection ≈ 70 % of total pipeline time → worth isolating.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO, RTDETR

import config

logger = logging.getLogger(__name__)


# =============================================================================
# Data container for a single detection
# =============================================================================

@dataclass
class Detection:
    """
    One detected object in a single frame.

    bbox  : (x1, y1, x2, y2) in pixel coordinates — top-left, bottom-right.
    conf  : YOLO confidence score in [0, 1].
    cls   : COCO class ID  (0 = person, 32 = sports ball, …).
    label : Human-readable class name string.
    """
    bbox:  Tuple[float, float, float, float]
    conf:  float
    cls:   int
    label: str

    # ── Derived helpers ───────────────────────────────────────────────────────

    @property
    def x1(self) -> float: return self.bbox[0]
    @property
    def y1(self) -> float: return self.bbox[1]
    @property
    def x2(self) -> float: return self.bbox[2]
    @property
    def y2(self) -> float: return self.bbox[3]

    @property
    def width(self)  -> float: return self.x2 - self.x1
    @property
    def height(self) -> float: return self.y2 - self.y1

    @property
    def centroid(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_tlwh(self) -> np.ndarray:
        """Return [top, left, width, height] as float32 array (DeepSORT format)."""
        return np.array([self.x1, self.y1, self.width, self.height], dtype=np.float32)

    def to_xyxy(self) -> np.ndarray:
        """Return [x1, y1, x2, y2, conf, cls] as float32 array (ByteTrack format)."""
        return np.array([self.x1, self.y1, self.x2, self.y2, self.conf, self.cls],
                        dtype=np.float32)


# =============================================================================
# Detector class
# =============================================================================

class YOLODetector:
    """
    Wraps Ultralytics models (YOLO or RT-DETR) for frame-level inference.

    Design decisions:
      - Model is loaded ONCE in __init__; predict() is cheap per-frame.
      - We pass the raw BGR frame directly — no manual resize needed because
        Ultralytics handles imgsz internally.
      - Half-precision (fp16) is enabled automatically on CUDA for ~2× speed.
      - We explicitly filter classes BEFORE returning to avoid tracking noise
        from non-player objects (cars, umbrellas, bags) that YOLO detects.
    """

    def __init__(self):
        self.device  = self._resolve_device(config.DEVICE)
        self.model   = self._load_model()
        self.classes = config.TARGET_CLASSES          # e.g. [0, 32]
        self.conf    = config.CONFIDENCE_THRESHOLD    # 0.25
        self.iou     = config.IOU_THRESHOLD           # 0.45
        self.imgsz   = config.INFERENCE_IMG_SIZE      # 1280
        self.min_h   = config.MIN_BOX_HEIGHT          # 15 px

        # Retrieve human-readable class names from the model.
        self.class_names: dict = self.model.names     # {0: 'person', 32: 'sports ball', …}

        logger.info(
            f"YOLODetector ready | model={config.YOLO_MODEL} | "
            f"device={self.device} | conf={self.conf} | imgsz={self.imgsz}"
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device_cfg: str) -> str:
        """
        Resolve "auto" to the best available device at runtime.
        Priority: CUDA > MPS (Apple Silicon) > CPU.
        """
        if device_cfg != "auto":
            return device_cfg
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self):
        """
        Load YOLOv8 weights. Ultralytics auto-downloads from GitHub releases
        on first run if the .pt file is not in the local cache (~/.cache/ultralytics).

        WHY not fine-tune on sports data by default:
          - COCO-pretrained yolov8m already achieves >90 % recall on standing/
            running people. Fine-tuning is only needed for non-person sports
            objects (cricket stumps, shuttlecock) not required here.
          - Reduces setup complexity for an interview assignment.
        """
        logger.info(f"Loading {config.YOLO_MODEL} …")
        
        # Dynamically load RTDETR or YOLO based on the config string
        if "rtdetr" in config.YOLO_MODEL.lower():
            model = RTDETR(config.YOLO_MODEL)
        else:
            model = YOLO(config.YOLO_MODEL)
            
        model.to(self.device)

        # Warm-up: run a blank inference so the first real frame is not slow.
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model.predict(dummy, verbose=False, device=self.device)
        logger.info("Model warm-up complete.")
        return model

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLOv8 inference on a single BGR frame.

        Args:
            frame: H×W×3 numpy array in BGR colour order (OpenCV default).

        Returns:
            List of Detection objects, filtered by class and min box height.
            Returns [] if frame is empty or model produces no results.
        """
        if frame is None or frame.size == 0:
            logger.warning("detect() received empty frame — skipping.")
            return []

        try:
            # ── Run inference ─────────────────────────────────────────────────
            # verbose=False suppresses per-frame console spam.
            # classes= filters INSIDE YOLO before NMS for slight speed gain.
            results = self.model.predict(
                source   = frame,
                conf     = self.conf,
                iou      = self.iou,
                imgsz    = self.imgsz,
                classes  = self.classes,
                device   = self.device,
                verbose  = False,
                half     = (self.device == "cuda"),   # fp16 only on CUDA
            )
        except Exception as exc:
            logger.error(f"YOLO inference failed: {exc}")
            return []

        if not results or results[0].boxes is None:
            return []

        detections: List[Detection] = []
        boxes = results[0].boxes  # Ultralytics Boxes object

        for box in boxes:
            # xyxy returns a tensor; .cpu().numpy() extracts as float array.
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            conf  = float(box.conf[0].cpu())
            cls   = int(box.cls[0].cpu())
            label = self.class_names.get(cls, str(cls))

            # ── Filter: minimum bounding-box height ───────────────────────────
            # WHY: Objects shorter than MIN_BOX_HEIGHT are too small to track
            # reliably — Kalman filter motion model breaks for sub-pixel jumps.
            box_h = y2 - y1
            if box_h < self.min_h:
                continue

            detections.append(Detection(
                bbox  = (x1, y1, x2, y2),
                conf  = conf,
                cls   = cls,
                label = label,
            ))

        return detections

    # ── Batch-to-numpy helpers for tracker input ─────────────────────────────

    @staticmethod
    def to_bytetrack_array(detections: List[Detection]) -> np.ndarray:
        """
        Convert detection list to shape (N, 6) float32 array:
            [x1, y1, x2, y2, confidence, class_id]

        ByteTrack (via supervision's ByteTracker) expects exactly this format.
        Returns empty (0, 6) array if no detections — tracker handles gracefully.
        """
        if not detections:
            return np.empty((0, 6), dtype=np.float32)
        return np.stack([d.to_xyxy() for d in detections])

    @staticmethod
    def to_deepsort_lists(
        detections: List[Detection],
    ) -> Tuple[List[np.ndarray], List[float], List[int]]:
        """
        Convert detection list to three parallel lists for deep_sort_realtime:
            bboxes_tlwh : list of [x, y, w, h] arrays
            confidences  : list of float scores
            class_ids    : list of int COCO class IDs

        DeepSORT's update() takes these three arguments separately.
        """
        bboxes, confs, clss = [], [], []
        for d in detections:
            bboxes.append(d.to_tlwh())
            confs.append(d.conf)
            clss.append(d.cls)
        return bboxes, confs, clss
