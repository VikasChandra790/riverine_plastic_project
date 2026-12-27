"""Real-time CSV event logger for riverine plastic crossing records."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List

from src.tripwire import CrossingEvent

CSV_COLUMNS = [
    "wall_timestamp_utc",
    "video_time_s",
    "frame_idx",
    "track_id",
    "class_name",
    "confidence",
    "speed_px_s",
    "speed_m_s",
    "direction",
    "total_count",
    "severity",
]


class EventCSVLogger:
    """Streams crossing events to a CSV file immediately for crash-safe logging."""

    def __init__(self, csv_path: Path | str) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self._file.flush()
        self.rows_written: int = 0

    def log(self, events: Iterable[CrossingEvent]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        wrote_any = False
        for ev in events:
            self._writer.writerow(
                {
                    "wall_timestamp_utc": now_iso,
                    "video_time_s": ev.video_time_s,
                    "frame_idx": ev.frame_idx,
                    "track_id": ev.track_id,
                    "class_name": ev.class_name,
                    "confidence": ev.confidence,
                    "speed_px_s": ev.speed_px_s,
                    "speed_m_s": ev.speed_m_s,
                    "direction": ev.direction,
                    "total_count": ev.total_count,
                    "severity": ev.severity,
                }
            )
            self.rows_written += 1
            wrote_any = True
        if wrote_any:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "EventCSVLogger":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def events_to_records(events: List[CrossingEvent]) -> List[dict]:
    """Convert CrossingEvent objects to plain dicts (handy for Streamlit tables/downloads)."""
    return [
        {
            "video_time_s": ev.video_time_s,
            "frame_idx": ev.frame_idx,
            "track_id": ev.track_id,
            "class_name": ev.class_name,
            "confidence": ev.confidence,
            "speed_px_s": ev.speed_px_s,
            "speed_m_s": ev.speed_m_s,
            "direction": ev.direction,
            "total_count": ev.total_count,
            "severity": ev.severity,
        }
        for ev in events
    ]
