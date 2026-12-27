"""End-to-end riverine plastic detection, tracking, counting & annotation pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import CLASS_NAMES, DEFAULT_CLASS_COLORS_BGR, load_settings, resolve_project_path
from src.preprocessor import apply_clahe_bgr, make_clahe_comparison
from src.tripwire import CrossingEvent, VirtualTripwireCounter
from src.visualizer import draw_annotations


@dataclass
class FrameResult:
    annotated_bgr: np.ndarray
    clahe_comparison_bgr: Optional[np.ndarray]
    detections: List[Tuple[int, float, float, float, float, str, float]]
    new_events: List[CrossingEvent]
    fps: float
    video_time_s: float
    severity: str
    influx_per_min: float
    total_count: int
    class_counts: Dict[str, int]
    avg_speed_px_s: float
    avg_speed_m_s: float


class RiverinePlasticPipeline:
    """Wraps CLAHE -> YOLOv8 -> ByteTrack -> VirtualTripwire -> Overlay rendering."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        use_clahe: Optional[bool] = None,
        clahe_clip_limit: Optional[float] = None,
        clahe_tile_grid: Optional[int] = None,
        tripwire_orientation: Optional[str] = None,
        tripwire_position: Optional[float] = None,
        tripwire_direction: Optional[str] = None,
        px_per_meter: Optional[float] = None,
        severity_thresholds: Optional[Dict[str, float]] = None,
        tracker_config: Optional[str | Path] = None,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.cfg = load_settings(config_path)
        det_cfg = self.cfg.get("detector", {})
        clahe_cfg = self.cfg.get("clahe", {})
        tw_cfg = self.cfg.get("tripwire", {})
        sev_cfg = self.cfg.get("severity", {})

        self.model_path = resolve_project_path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {self.model_path}. "
                "Train on Google Colab T4 and place best.pt (or best.onnx) in models/."
            )

        self.model = YOLO(str(self.model_path), task="detect")
        self.device = device
        self.conf = float(conf if conf is not None else det_cfg.get("conf", 0.30))
        self.iou = float(iou if iou is not None else det_cfg.get("iou", 0.45))
        self.imgsz = int(imgsz if imgsz is not None else det_cfg.get("imgsz", 640))

        self.use_clahe = bool(use_clahe if use_clahe is not None else clahe_cfg.get("enabled", True))
        self.clahe_clip_limit = float(
            clahe_clip_limit if clahe_clip_limit is not None else clahe_cfg.get("clip_limit", 2.0)
        )
        self.clahe_tile_grid = int(
            clahe_tile_grid if clahe_tile_grid is not None else clahe_cfg.get("tile_grid_size", 8)
        )

        self.tracker_config = str(
            resolve_project_path(tracker_config or det_cfg.get("tracker_config", "configs/bytetrack_river.yaml"))
        )

        # Prefer model's own class names when available, falling back to canonical 4 classes
        model_names = getattr(self.model, "names", None)
        if isinstance(model_names, dict) and model_names:
            self.class_names = [str(model_names[k]) for k in sorted(model_names.keys())]
        else:
            self.class_names = list(CLASS_NAMES)

        raw_colors = self.cfg.get("project", {}).get("class_colors_bgr", {})
        self.class_colors = {
            k: tuple(v) for k, v in (raw_colors or DEFAULT_CLASS_COLORS_BGR).items()
        }

        self.tripwire = VirtualTripwireCounter(
            class_names=self.class_names,
            orientation=tripwire_orientation or tw_cfg.get("orientation", "horizontal"),
            position_ratio=float(
                tripwire_position if tripwire_position is not None else tw_cfg.get("position_ratio", 0.55)
            ),
            direction=tripwire_direction or tw_cfg.get("direction", "any"),
            deadzone_px=float(tw_cfg.get("deadzone_px", 4.0)),
            px_per_meter=float(px_per_meter if px_per_meter is not None else tw_cfg.get("px_per_meter", 120.0)),
            window_seconds=float(sev_cfg.get("window_seconds", 60.0)),
            min_window_seconds=float(sev_cfg.get("min_window_seconds", 10.0)),
            thresholds_per_min=severity_thresholds or sev_cfg.get("thresholds_per_min"),
        )

        self._ema_fps: float = 0.0
        self._frame_idx: int = 0

    def reset(self) -> None:
        """Reset tracking state, counters, and FPS smoother for a new video stream."""
        self.tripwire.reset()
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            for tr in getattr(self.model.predictor, "trackers", []) or []:
                if hasattr(tr, "reset"):
                    tr.reset()
        self._ema_fps = 0.0
        self._frame_idx = 0

    def _extract_detections(self, result) -> List[Tuple[int, float, float, float, float, str, float]]:
        detections: List[Tuple[int, float, float, float, float, str, float]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        names = result.names or {i: n for i, n in enumerate(self.class_names)}
        for i in range(len(xyxy)):
            if track_ids is None:
                continue  # ignore untracked transient boxes to prevent double counting
            x1, y1, x2, y2 = xyxy[i]
            cid = int(cls_ids[i])
            cls_name = str(names.get(cid, str(cid)))
            detections.append((int(track_ids[i]), float(x1), float(y1), float(x2), float(y2), cls_name, float(confs[i])))
        return detections

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        video_time_s: float,
        show_trails: bool = True,
        return_clahe_comparison: bool = False,
    ) -> FrameResult:
        t0 = time.perf_counter()
        self._frame_idx += 1

        if self.use_clahe:
            proc_bgr = apply_clahe_bgr(
                raw_bgr,
                clip_limit=self.clahe_clip_limit,
                tile_grid_size=self.clahe_tile_grid,
            )
        else:
            proc_bgr = raw_bgr

        comp = make_clahe_comparison(raw_bgr, proc_bgr) if (return_clahe_comparison and self.use_clahe) else None

        # Only pass device arg for PyTorch .pt weights; ONNX/OpenVINO select runtime automatically
        track_kwargs = dict(
            source=proc_bgr,
            persist=True,
            tracker=self.tracker_config,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )
        if str(self.model_path).endswith(".pt"):
            track_kwargs["device"] = self.device

        results = self.model.track(**track_kwargs)
        detections = self._extract_detections(results[0]) if results else []

        h, w = proc_bgr.shape[:2]
        new_events = self.tripwire.update(
            detections=detections,
            frame_w=w,
            frame_h=h,
            frame_idx=self._frame_idx,
            video_time_s=video_time_s,
        )

        elapsed = max(1e-6, time.perf_counter() - t0)
        inst_fps = 1.0 / elapsed
        self._ema_fps = inst_fps if self._ema_fps == 0.0 else (0.85 * self._ema_fps + 0.15 * inst_fps)

        annotated = draw_annotations(
            frame_bgr=proc_bgr,
            detections=detections,
            tripwire=self.tripwire,
            fps=self._ema_fps,
            video_time_s=video_time_s,
            class_colors=self.class_colors,
            show_trails=show_trails,
        )

        severity = self.tripwire.classify_severity(video_time_s)
        return FrameResult(
            annotated_bgr=annotated,
            clahe_comparison_bgr=comp,
            detections=detections,
            new_events=new_events,
            fps=self._ema_fps,
            video_time_s=video_time_s,
            severity=severity,
            influx_per_min=self.tripwire.influx_rate_per_min(video_time_s),
            total_count=self.tripwire.total_count,
            class_counts={c: int(self.tripwire.class_counts.get(c, 0)) for c in self.class_names},
            avg_speed_px_s=self.tripwire.avg_speed_px_s,
            avg_speed_m_s=self.tripwire.avg_speed_m_s,
        )
