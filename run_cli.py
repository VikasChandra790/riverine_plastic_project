"""Headless CLI runner for video files, webcams, or RTSP CCTV streams.

Examples:
    python run_cli.py --model models/best.pt --source data/sample_videos/river.mp4
    python run_cli.py --model models/best.onnx --source data/sample_videos/river.mp4 --no-clahe
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm

from src.config import PROJECT_ROOT
from src.logger import EventCSVLogger
from src.pipeline import RiverinePlasticPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Riverine Plastic Waste detection & tracking.")
    parser.add_argument("--model", type=str, required=True, help="Path to .pt, .onnx, or OpenVINO model dir.")
    parser.add_argument("--source", type=str, required=True, help="Video path, camera index (0), or RTSP URL.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-clahe", action="store_true", help="Disable LAB-luminance CLAHE preprocessing.")
    parser.add_argument("--orientation", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--position", type=float, default=0.55, help="Normalized tripwire position (0.05..0.95).")
    parser.add_argument("--direction", choices=["any", "down", "up", "right", "left"], default="any")
    parser.add_argument("--px-per-meter", type=float, default=120.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    pipeline = RiverinePlasticPipeline(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        use_clahe=not args.no_clahe,
        tripwire_orientation=args.orientation,
        tripwire_position=args.position,
        tripwire_direction=args.direction,
        px_per_meter=args.px_per_meter,
        device=args.device,
    )

    cap_src = int(args.source) if args.source.strip().isdigit() else args.source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_src <= 1.0 or fps_src > 120.0:
        fps_src = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_video = args.out_dir / f"annotated_{stamp}.mp4"
    out_csv = args.out_dir / f"counts_{stamp}.csv"
    out_json = args.out_dir / f"summary_{stamp}.json"

    writer = None
    frame_idx = 0
    t_start = time.perf_counter()
    pbar = tqdm(total=(args.max_frames or total_frames or None), desc="Processing frames")

    with EventCSVLogger(out_csv) as logger:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if args.max_frames > 0 and frame_idx > args.max_frames:
                    break
                res = pipeline.process_frame(frame, video_time_s=frame_idx / fps_src)
                if res.new_events:
                    logger.log(res.new_events)
                if writer is None:
                    h, w = res.annotated_bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h)
                    )
                writer.write(res.annotated_bgr)
                pbar.update(1)
        finally:
            pbar.close()
            cap.release()
            if writer is not None:
                writer.release()

    wall_elapsed = max(1e-6, time.perf_counter() - t_start)
    summary = {
        "model": str(args.model),
        "source": str(args.source),
        "clahe_enabled": not args.no_clahe,
        "frames_processed": frame_idx,
        "wall_time_s": round(wall_elapsed, 2),
        "avg_fps": round(frame_idx / wall_elapsed, 2),
        "total_count": pipeline.tripwire.total_count,
        "class_counts": {c: int(pipeline.tripwire.class_counts.get(c, 0)) for c in pipeline.class_names},
        "avg_speed_px_s": round(pipeline.tripwire.avg_speed_px_s, 2),
        "avg_speed_m_s": round(pipeline.tripwire.avg_speed_m_s, 3),
        "final_severity": pipeline.tripwire.classify_severity(frame_idx / fps_src),
        "annotated_video": str(out_video),
        "csv_log": str(out_csv),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
