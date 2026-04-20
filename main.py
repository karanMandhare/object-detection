"""
main.py — Pipeline Orchestrator
=================================

Entry point for the Multi-Object Detection & Tracking pipeline.

Execution flow:
  1. Parse CLI arguments (override config.py defaults).
  2. Download video with yt-dlp if a YouTube URL is supplied.
  3. Open video with OpenCV VideoCapture.
  4. Initialise YOLODetector, Tracker, Annotator.
  5. Frame loop: skip → detect → track → annotate → write.
  6. Post-processing: heatmap, count-over-time plot, CSV flush.

Usage:
  python main.py                                      # uses config.py defaults
  python main.py --video <URL_or_path>               # override video source
  python main.py --video <URL> --conf 0.25 --tracker bytetrack
  python main.py --video <URL> --tracker deepsort --device cpu
"""

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

# ── Project modules ───────────────────────────────────────────────────────────
import config
from annotator import Annotator
from detector import YOLODetector
from tracker import build_tracker, TrackedObject

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "[%(asctime)s] %(levelname)-8s  %(name)s — %(message)s",
    datefmt= "%H:%M:%S",
)
logger = logging.getLogger("main")


# =============================================================================
# Video download helper
# =============================================================================

def download_video(url: str, out_dir: str = "assets") -> str:
    """
    Download a YouTube (or any yt-dlp-supported) video to `out_dir`.

    WHY yt-dlp over pytube:
      - yt-dlp is actively maintained; pytube breaks frequently on YouTube
        signature cipher changes.
      - Supports format selection (720p mp4) out of the box.
      - Can download from 1000+ sites beyond YouTube.

    Returns the local file path of the downloaded video.
    Raises RuntimeError if download fails.
    """
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    out_template = os.path.join(out_dir, "%(title).50s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--format",    "best[height<=720][ext=mp4]/best[ext=mp4]/best",
        "--output",    out_template,
        "--no-playlist",
        "--print",     "after_move:filepath",   # prints final path to stdout
        # Add extractor arg to bypass JS engine requirement for some videos
        "--extractor-args", "youtube:player_client=default",
        url,
    ]

    logger.info(f"Downloading video: {url}")
    logger.info(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output = True,
            text           = True,
            check          = True,
        )
        # yt-dlp --print filepath outputs the path as the last line
        lines    = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
        filepath = lines[-1] if lines else None

        if not filepath or not os.path.exists(filepath):
            # Fallback: find newest file in out_dir
            files    = sorted(Path(out_dir).glob("*.*"), key=os.path.getmtime)
            filepath = str(files[-1]) if files else None

        if not filepath or not os.path.exists(filepath):
            raise RuntimeError("yt-dlp did not produce an output file.")

        logger.info(f"Downloaded to: {filepath}")
        return filepath

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"yt-dlp failed:\nSTDOUT: {exc.stdout}\nSTDERR: {exc.stderr}"
        ) from exc


# =============================================================================
# Statistics helpers
# =============================================================================

def save_count_plot(frame_indices: List[int], counts: List[int], path: str) -> None:
    """
    Save a PNG chart of active object count over time.
    Uses only matplotlib (no seaborn dependency).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend for headless servers
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_indices, counts, color="#00b4d8", linewidth=1.2)
        ax.fill_between(frame_indices, counts, alpha=0.25, color="#00b4d8")
        ax.set_xlabel("Frame index")
        ax.set_ylabel("Active tracked objects")
        ax.set_title("Object Count Over Time")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close(fig)
        logger.info(f"Count plot saved → {path}")
    except Exception as exc:
        logger.warning(f"Could not save count plot: {exc}")


# =============================================================================
# CSV writer
# =============================================================================

class TrackingCSVWriter:
    """
    Writes one row per tracked object per frame.
    Columns: frame_idx, track_id, label, x1, y1, x2, y2, conf, speed_px
    """

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f  = open(path, "w", newline="")
        self._w  = csv.writer(self._f)
        self._w.writerow(
            ["frame_idx", "track_id", "label",
             "x1", "y1", "x2", "y2", "conf", "speed_px"]
        )

    def write(self, frame_idx: int, objects: List[TrackedObject]) -> None:
        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            self._w.writerow([
                frame_idx, obj.track_id, obj.label,
                f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                f"{obj.conf:.3f}", f"{obj.speed_px:.1f}",
            ])

    def close(self) -> None:
        self._f.close()


# =============================================================================
# Main pipeline
# =============================================================================

def run_pipeline(
    video_source: str,
    output_path:  str,
    conf:         float,
    tracker_name: str,
    frame_skip:   int,
    device:       str,
    max_frames:   int = 0,
) -> None:
    """
    Full pipeline: detect → track → annotate → save.

    Args:
        video_source  : Local file path or YouTube URL.
        output_path   : Where to save annotated mp4.
        conf          : YOLO confidence threshold.
        tracker_name  : "bytetrack" or "deepsort".
        frame_skip    : Process every Nth frame (1 = every frame).
        device        : "auto" | "cuda" | "mps" | "cpu".
        max_frames    : Stop after N frames (0 = process entire video).
    """

    # ── Apply CLI overrides to config ─────────────────────────────────────────
    config.CONFIDENCE_THRESHOLD = conf
    config.TRACKER              = tracker_name
    config.FRAME_SKIP           = frame_skip
    config.DEVICE               = device

    # ── Download if URL ───────────────────────────────────────────────────────
    if video_source.startswith(("http://", "https://", "www.")):
        try:
            video_source = download_video(video_source)
        except RuntimeError as exc:
            logger.error(str(exc))
            logger.error(
                "yt-dlp not installed or download failed. "
                "Install with: pip install yt-dlp   OR   supply a local file path."
            )
            sys.exit(1)

    # ── Open video ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_source}")
        sys.exit(1)

    src_fps    = cap.get(cv2.CAP_PROP_FPS)     or 30.0
    src_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(
        f"Video opened: {src_w}×{src_h} @ {src_fps:.1f} fps, "
        f"~{total_frames} frames"
    )

    # ── Output video writer ───────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, src_fps, (src_w, src_h))

    if not writer.isOpened():
        logger.error(f"Cannot create output video: {output_path}")
        cap.release()
        sys.exit(1)

    # ── Initialise modules ────────────────────────────────────────────────────
    logger.info("Initialising detector …")
    detector  = YOLODetector()

    logger.info(f"Initialising tracker ({tracker_name}) …")
    tracker   = build_tracker()

    annotator = Annotator()

    csv_writer = TrackingCSVWriter(config.TRACKING_CSV)

    # ── Statistics accumulators ───────────────────────────────────────────────
    stat_frames:  List[int] = []
    stat_counts:  List[int] = []
    total_ids_seen = set()

    # ── Frame loop ────────────────────────────────────────────────────────────
    frame_idx   = 0      # absolute frame counter (includes skipped frames)
    proc_idx    = 0      # processed-frame counter
    t_loop_start = time.time()
    fps_display  = 0.0
    t_last_fps   = time.time()
    fps_count    = 0

    logger.info("Starting frame loop … (press Ctrl+C to stop early)")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                logger.info("End of video.")
                break

            if max_frames > 0 and frame_idx >= max_frames:
                logger.info(f"Reached max_frames={max_frames}, stopping.")
                break

            # ── Frame-skip logic ─────────────────────────────────────────────
            # WHY skip even-indexed frames instead of odd:
            #   We always process frame 0 (first frame) for an early sanity check.
            if frame_skip > 1 and frame_idx % frame_skip != 0:
                # Write the PREVIOUS annotated frame again to maintain output FPS.
                # This ensures the output video duration matches the source.
                if proc_idx > 0:
                    writer.write(last_annotated)  # type: ignore[name-defined]
                frame_idx += 1
                continue

            # ── Detect ───────────────────────────────────────────────────────
            t_det_start = time.time()
            detections  = detector.detect(frame)
            t_det_end   = time.time()

            # ── Track ────────────────────────────────────────────────────────
            tracked_objects = tracker.update(detections, frame, frame_idx)

            # ── Update statistics ─────────────────────────────────────────────
            for obj in tracked_objects:
                total_ids_seen.add(obj.track_id)

            stat_frames.append(frame_idx)
            stat_counts.append(len(tracked_objects))

            csv_writer.write(frame_idx, tracked_objects)

            # ── Rolling FPS calculation ───────────────────────────────────────
            fps_count += 1
            now = time.time()
            if now - t_last_fps >= 1.0:
                fps_display = fps_count / (now - t_last_fps)
                fps_count   = 0
                t_last_fps  = now

            # ── Annotate ─────────────────────────────────────────────────────
            annotated     = annotator.annotate(frame, tracked_objects, frame_idx, fps_display)
            last_annotated = annotated

            # ── Write output frame ────────────────────────────────────────────
            writer.write(annotated)

            proc_idx  += 1
            frame_idx += 1

            # ── Progress log every 50 processed frames ────────────────────────
            if proc_idx % 50 == 0:
                elapsed  = time.time() - t_loop_start
                pct      = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                det_ms   = (t_det_end - t_det_start) * 1000
                logger.info(
                    f"  [{pct:5.1f}%]  frame={frame_idx:05d}  "
                    f"tracked={len(tracked_objects):2d}  "
                    f"total_ids={len(total_ids_seen):3d}  "
                    f"det={det_ms:.0f}ms  fps={fps_display:.1f}"
                )

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")

    finally:
        cap.release()
        writer.release()
        csv_writer.close()

    # ── Post-processing ───────────────────────────────────────────────────────
    total_time = time.time() - t_loop_start
    logger.info(
        f"\n{'='*60}\n"
        f"  Pipeline complete in {total_time:.1f} s\n"
        f"  Frames processed  : {proc_idx}\n"
        f"  Unique IDs issued  : {len(total_ids_seen)}\n"
        f"  Avg proc FPS      : {proc_idx / max(total_time, 1e-6):.1f}\n"
        f"  Output video      : {output_path}\n"
        f"  Tracking CSV      : {config.TRACKING_CSV}\n"
        f"{'='*60}"
    )

    # Save heatmap
    if config.SAVE_HEATMAP:
        heatmap_img = annotator.get_heatmap_image()
        if heatmap_img is not None:
            cv2.imwrite(config.HEATMAP_PATH, heatmap_img)
            logger.info(f"Heatmap saved → {config.HEATMAP_PATH}")

    # Save count-over-time plot
    if config.SAVE_COUNT_PLOT and stat_frames:
        save_count_plot(stat_frames, stat_counts, config.COUNT_PLOT_PATH)


# =============================================================================
# CLI argument parser
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-Object Detection & Persistent ID Tracking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--video",
        type    = str,
        default = config.VIDEO_SOURCE,
        help    = "YouTube URL or local video file path.",
    )
    p.add_argument(
        "--output",
        type    = str,
        default = config.OUTPUT_PATH,
        help    = "Output annotated video path.",
    )
    p.add_argument(
        "--conf",
        type    = float,
        default = config.CONFIDENCE_THRESHOLD,
        help    = "YOLO confidence threshold (0.0–1.0).",
    )
    p.add_argument(
        "--tracker",
        type    = str,
        default = config.TRACKER,
        choices = ["bytetrack", "deepsort"],
        help    = "Tracking algorithm.",
    )
    p.add_argument(
        "--skip",
        type    = int,
        default = config.FRAME_SKIP,
        help    = "Process every Nth frame (1 = all frames).",
    )
    p.add_argument(
        "--device",
        type    = str,
        default = config.DEVICE,
        choices = ["auto", "cpu", "cuda", "mps"],
        help    = "Compute device.",
    )
    p.add_argument(
        "--max-frames",
        type    = int,
        default = 0,
        help    = "Stop after N frames. 0 = full video.",
    )
    return p.parse_args()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    args = parse_args()

    logger.info("=" * 60)
    logger.info("  Sports Multi-Object Detection & Tracking Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Video   : {args.video}")
    logger.info(f"  Tracker : {args.tracker}")
    logger.info(f"  Conf    : {args.conf}")
    logger.info(f"  Skip    : {args.skip}")
    logger.info(f"  Device  : {args.device}")
    logger.info("=" * 60)

    run_pipeline(
        video_source  = args.video,
        output_path   = args.output,
        conf          = args.conf,
        tracker_name  = args.tracker,
        frame_skip    = args.skip,
        device        = args.device,
        max_frames    = args.max_frames,
    )
