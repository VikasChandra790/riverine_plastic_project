"""Frame annotation utilities: boxes, persistent IDs, trails, tripwire, and HUD."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_CLASS_COLORS_BGR, SEVERITY_COLORS_BGR
from src.tripwire import VirtualTripwireCounter


def draw_annotations(
    frame_bgr: np.ndarray,
    detections: List[Tuple[int, float, float, float, float, str, float]],
    tripwire: VirtualTripwireCounter,
    fps: float,
    video_time_s: float,
    class_colors: Dict[str, Tuple[int, int, int]] | None = None,
    show_trails: bool = True,
) -> np.ndarray:
    """Render bounding boxes, class+ID labels, motion trails, tripwire, and status HUD."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    colors = class_colors or DEFAULT_CLASS_COLORS_BGR
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Draw virtual tripwire (glows bright green-yellow briefly on crossing)
    p1, p2 = tripwire.line_endpoints(w, h)
    wire_color = (0, 255, 180) if tripwire.flash_frames_left > 0 else (0, 220, 255)
    wire_thick = 4 if tripwire.flash_frames_left > 0 else 2
    cv2.line(canvas, p1, p2, wire_color, wire_thick, cv2.LINE_AA)
    lbl_pos = (p1[0] + 10, max(24, p1[1] - 8)) if tripwire.orientation == "horizontal" else (p1[0] + 8, 28)
    cv2.putText(canvas, "VIRTUAL TRIPWIRE", lbl_pos, font, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, "VIRTUAL TRIPWIRE", lbl_pos, font, 0.52, wire_color, 1, cv2.LINE_AA)

    # 2. Draw motion trails, boxes, and persistent IDs
    for track_id, x1, y1, x2, y2, cls_name, conf in detections:
        stable_state = tripwire.tracks.get(track_id)
        disp_cls = stable_state.last_class if stable_state else cls_name
        color = tuple(int(c) for c in colors.get(disp_cls, (255, 255, 255)))
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

        if show_trails:
            trail = tripwire.get_trail(track_id)
            for i in range(1, len(trail)):
                thickness = max(1, int(np.sqrt(i / max(1, len(trail))) * 3))
                cv2.line(canvas, trail[i - 1], trail[i], color, thickness, cv2.LINE_AA)

        box_thick = 3 if track_id in tripwire.counted_ids else 2
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, box_thick)

        cx, cy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
        cv2.circle(canvas, (cx, cy), 3, color, -1)

        counted_mark = " [C]" if track_id in tripwire.counted_ids else ""
        label = f"#{track_id} {disp_cls} {conf:.2f}{counted_mark}"
        (tw, th), baseline = cv2.getTextSize(label, font, 0.52, 1)
        ty1 = max(0, iy1 - th - baseline - 6)
        cv2.rectangle(canvas, (ix1, ty1), (ix1 + tw + 8, ty1 + th + baseline + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (ix1 + 4, ty1 + th + 3),
            font,
            0.52,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # 3. Top status HUD bar
    severity = tripwire.classify_severity(video_time_s)
    sev_color = SEVERITY_COLORS_BGR.get(severity, (200, 200, 200))
    rate = tripwire.influx_rate_per_min(video_time_s)

    overlay = canvas.copy()
    hud_h = 44
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (18, 24, 34), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    counts_str = " | ".join(
        f"{c[:4].upper()}: {tripwire.class_counts.get(c, 0)}" for c in tripwire.class_names
    )
    hud_left = f"FPS: {fps:4.1f}  |  TOTAL: {tripwire.total_count}  |  {counts_str}  |  {rate:4.1f}/min"
    cv2.putText(canvas, hud_left, (12, 28), font, 0.50, (240, 245, 250), 1, cv2.LINE_AA)

    # Severity pill on the top-right
    pill_text = f"STATUS: {severity.upper()}"
    (pw, ph), _ = cv2.getTextSize(pill_text, font, 0.52, 2)
    px1 = max(w - pw - 26, 12)
    cv2.rectangle(canvas, (px1, 8), (w - 10, 36), sev_color, -1)
    cv2.putText(canvas, pill_text, (px1 + 8, 28), font, 0.52, (15, 15, 15), 2, cv2.LINE_AA)

    return canvas
