"""LAB-space CLAHE pre-processing for aquatic glare and reflection suppression."""

from __future__ import annotations

import cv2
import numpy as np


def apply_clahe_bgr(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to the L channel in LAB space.

    Operating solely on the luminance channel suppresses dynamic surface glare and
    enhances contrast of semi-transparent bottles/bags without distorting object color.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    tile = max(2, int(tile_grid_size))
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def make_clahe_comparison(
    raw_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    label_left: str = "Raw Frame (with glare)",
    label_right: str = "CLAHE Enhanced (LAB L-channel)",
) -> np.ndarray:
    """Create a side-by-side comparison frame for dashboard/viva demonstration."""
    h, w = raw_bgr.shape[:2]
    half_w = w // 2
    left = cv2.resize(raw_bgr[:, :half_w], (half_w, h))
    right = cv2.resize(enhanced_bgr[:, :half_w], (half_w, h))
    combined = np.hstack((left, right))

    cv2.line(combined, (half_w, 0), (half_w, h), (255, 255, 255), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, x in [(label_left, 12), (label_right, half_w + 12)]:
        cv2.putText(combined, text, (x, 28), font, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(combined, text, (x, 28), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return combined
