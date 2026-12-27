"""Evaluation & Benchmark suite matching all PPT KPIs.

Computes:
1. Detection metrics (Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95) on val/test split.
2. CPU FPS benchmark comparing one or more model formats (.pt, .onnx, *_openvino_model/).
3. Tripwire Counting Error (%) vs. manual ground-truth counts.

Example:
    python scripts/evaluate_and_benchmark.py \
        --models models/best.pt models/best.onnx \
        --data data/merged/data.yaml \
        --video data/sample_videos/test_river.mp4 \
        --ground-truth-count 24
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import RiverinePlasticPipeline


def benchmark_fps(model_path: str, imgsz: int = 640, warmup: int = 10, runs: int = 60) -> Dict[str, float]:
    """Measure pure inference FPS on CPU using synthetic frames."""
    from ultralytics import YOLO

    model = YOLO(model_path, task="detect")
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    kwargs = {"source": dummy, "imgsz": imgsz, "verbose": False}
    if model_path.endswith(".pt"):
        kwargs["device"] = "cpu"

    for _ in range(warmup):
        model.predict(**kwargs)

    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(**kwargs)
    elapsed = max(1e-6, time.perf_counter() - t0)
    fps = runs / elapsed
    latency_ms = (elapsed / runs) * 1000.0
    return {"model": model_path, "cpu_fps": round(fps, 2), "latency_ms": round(latency_ms, 2)}


def evaluate_detection(model_path: str, data_yaml: str, split: str = "test", imgsz: int = 640) -> dict:
    from ultralytics import YOLO

    model = YOLO(model_path, task="detect")
    metrics = model.val(data=data_yaml, split=split, imgsz=imgsz, device="cpu", verbose=False)
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    per_class = {}
    if hasattr(metrics.box, "ap50") and metrics.box.ap50 is not None:
        names = model.names or {}
        for idx, ap50 in enumerate(metrics.box.ap50):
            ap = float(metrics.box.ap[idx]) if idx < len(metrics.box.ap) else 0.0
            per_class[str(names.get(idx, idx))] = {
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(ap, 4),
            }
    return {
        "model": model_path,
        "split": split,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "per_class": per_class,
        "kpi_map50_pass": float(metrics.box.map50) >= 0.85,
    }


def evaluate_counting_error(
    model_path: str, video_path: str, ground_truth_count: int, use_clahe: bool = True, position: float = 0.55
) -> dict:
    pipeline = RiverinePlasticPipeline(
        model_path=model_path,
        use_clahe=use_clahe,
        tripwire_position=position,
        device="cpu",
    )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        pipeline.process_frame(frame, video_time_s=idx / fps_src)
    cap.release()

    pred = pipeline.tripwire.total_count
    err_pct = abs(pred - ground_truth_count) / max(1, ground_truth_count) * 100.0
    return {
        "video": video_path,
        "ground_truth_count": ground_truth_count,
        "predicted_count": pred,
        "absolute_error": abs(pred - ground_truth_count),
        "counting_error_pct": round(err_pct, 2),
        "kpi_error_pass": err_pct < 5.0,
        "class_counts": {c: int(pipeline.tripwire.class_counts.get(c, 0)) for c in pipeline.class_names},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detection accuracy, CPU FPS, and counting error.")
    parser.add_argument("--models", nargs="+", required=True, help="One or more model paths (.pt/.onnx/openvino dir).")
    parser.add_argument("--data", type=str, default=None, help="Path to data.yaml for mAP evaluation.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=60, help="Benchmark inference iterations.")
    parser.add_argument("--video", type=str, default=None, help="Test video for counting error evaluation.")
    parser.add_argument("--ground-truth-count", type=int, default=None, help="Manual count of crossings.")
    parser.add_argument("--position", type=float, default=0.55)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "benchmark_report.json")
    args = parser.parse_args()

    report: Dict[str, List | dict] = {"fps_benchmarks": [], "detection_metrics": [], "counting_error": None}

    print("=== CPU FPS BENCHMARK ===")
    for m in args.models:
        res = benchmark_fps(m, imgsz=args.imgsz, runs=args.runs)
        report["fps_benchmarks"].append(res)
        status = "PASS (>25 FPS)" if res["cpu_fps"] > 25.0 else "BELOW 25 FPS (export to ONNX/OpenVINO)"
        print(f"  {Path(m).name:30s} -> {res['cpu_fps']:6.2f} FPS ({res['latency_ms']:6.2f} ms/frame) [{status}]")

    if args.data:
        print("\n=== DETECTION METRICS ===")
        for m in args.models:
            det = evaluate_detection(m, args.data, split=args.split, imgsz=args.imgsz)
            report["detection_metrics"].append(det)
            print(
                f"  {Path(m).name:30s} -> P={det['precision']:.3f} R={det['recall']:.3f} "
                f"F1={det['f1']:.3f} mAP@0.5={det['mAP50']:.3f} mAP@0.5:0.95={det['mAP50_95']:.3f}"
            )
            for cls_name, vals in det["per_class"].items():
                print(f"      - {cls_name:10s}: mAP@0.5={vals['mAP50']:.3f}, mAP@0.5:0.95={vals['mAP50_95']:.3f}")

    if args.video and args.ground_truth_count is not None:
        print("\n=== COUNTING ERROR ===")
        ce = evaluate_counting_error(
            args.models[0],
            args.video,
            args.ground_truth_count,
            use_clahe=not args.no_clahe,
            position=args.position,
        )
        report["counting_error"] = ce
        print(
            f"  GT={ce['ground_truth_count']} | Pred={ce['predicted_count']} | "
            f"Error={ce['counting_error_pct']:.2f}% [{'PASS (<5%)' if ce['kpi_error_pass'] else 'CHECK THRESHOLDS'}]"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {args.out}")


if __name__ == "__main__":
    main()
