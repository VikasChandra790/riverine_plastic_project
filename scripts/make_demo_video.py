"""Generate a short synthetic river video with glare streaks and drifting objects.

Used ONLY for quick local smoke testing of the tripwire, CLAHE, CSV logger,
and Streamlit UI before uploading real river footage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_synthetic_river_video(out_path: Path, width: int = 960, height: int = 540, fps: int = 25, seconds: int = 8) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.default_rng(7)
    n_frames = fps * seconds

    # Create 6 drifting mock debris items crossing vertically from top to bottom
    objects = [
        {"x": 160, "y": -40, "vy": 95, "w": 38, "h": 72, "color": (210, 235, 250), "label": "bottle"},
        {"x": 340, "y": -120, "vy": 85, "w": 64, "h": 54, "color": (235, 235, 230), "label": "bag"},
        {"x": 520, "y": -70, "vy": 110, "w": 42, "h": 30, "color": (50, 90, 220), "label": "wrapper"},
        {"x": 680, "y": -160, "vy": 80, "w": 56, "h": 46, "color": (245, 245, 245), "label": "thermocol"},
        {"x": 260, "y": -260, "vy": 100, "w": 36, "h": 68, "color": (190, 220, 245), "label": "bottle"},
        {"x": 760, "y": -290, "vy": 90, "w": 48, "h": 34, "color": (40, 175, 235), "label": "wrapper"},
    ]

    yy, xx = np.mgrid[0:height, 0:width]
    for f in range(n_frames):
        t = f / fps
        # Base murky river water gradient + moving ripples
        wave = (np.sin(yy * 0.06 + t * 4.0) + np.cos(xx * 0.03 - t * 2.0)) * 8.0
        frame = np.zeros((height, width, 3), dtype=np.float32)
        frame[..., 0] = 88 + wave
        frame[..., 1] = 104 + wave * 0.9
        frame[..., 2] = 68 + wave * 0.6

        # Simulated bright sun glare patch
        glare = np.exp(-(((xx - (460 + 40 * np.sin(t))) / 180.0) ** 2 + ((yy - 180) / 95.0) ** 2))
        frame += glare[..., None] * 95.0

        noise = rng.normal(0, 3.0, size=frame.shape)
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)

        for obj in objects:
            cy = int(obj["y"] + obj["vy"] * t)
            cx = int(obj["x"] + 8 * np.sin(t * 2.0 + obj["x"]))
            x1, y1 = cx - obj["w"] // 2, cy - obj["h"] // 2
            x2, y2 = cx + obj["w"] // 2, cy + obj["h"] // 2
            if y2 < 0 or y1 > height:
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), obj["color"], -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 40), 2)

        writer.write(frame)

    writer.release()
    print(f"Wrote synthetic test video -> {out_path} ({n_frames} frames @ {fps} FPS)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "sample_videos" / "synthetic_river.mp4")
    args = parser.parse_args()
    generate_synthetic_river_video(args.out)
