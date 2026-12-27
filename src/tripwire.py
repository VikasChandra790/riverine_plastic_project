"""Directional virtual tripwire counting, flow velocity estimation, and severity grading."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np


@dataclass
class CrossingEvent:
    """Single validated tripwire crossing event (one per persistent track ID)."""

    frame_idx: int
    video_time_s: float
    track_id: int
    class_name: str
    confidence: float
    speed_px_s: float
    speed_m_s: float
    direction: str
    total_count: int
    severity: str


@dataclass
class TrackState:
    history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=40)
    )  # (cx, cy, video_time_s)
    last_side: Optional[int] = None  # -1, 0, or +1 relative to tripwire
    last_class: str = "unknown"
    last_conf: float = 0.0
    class_votes: Counter = field(default_factory=Counter)


class VirtualTripwireCounter:
    """Counts tracked plastic debris once per ID when crossing a virtual tripwire."""

    def __init__(
        self,
        class_names: List[str],
        orientation: str = "horizontal",
        position_ratio: float = 0.55,
        direction: str = "any",
        deadzone_px: float = 4.0,
        px_per_meter: float = 120.0,
        window_seconds: float = 60.0,
        min_window_seconds: float = 10.0,
        thresholds_per_min: Optional[Dict[str, float]] = None,
    ) -> None:
        self.class_names = list(class_names)
        self.orientation = orientation.lower()
        self.position_ratio = float(np.clip(position_ratio, 0.05, 0.95))
        self.direction = direction.lower()
        self.deadzone_px = float(deadzone_px)
        self.px_per_meter = max(1.0, float(px_per_meter))
        self.window_seconds = max(5.0, float(window_seconds))
        self.min_window_seconds = max(1.0, float(min_window_seconds))
        self.thresholds = thresholds_per_min or {"low": 1, "moderate": 6, "severe": 15}
        self.reset()

    def reset(self) -> None:
        self.tracks: Dict[int, TrackState] = {}
        self.counted_ids: Set[int] = set()
        self.class_counts: Counter = Counter({c: 0 for c in self.class_names})
        self.total_count: int = 0
        self.crossing_times: Deque[float] = deque()
        self.recent_speeds_px_s: Deque[float] = deque(maxlen=50)
        self.events: List[CrossingEvent] = []
        self.flash_frames_left: int = 0

    def line_endpoints(self, frame_w: int, frame_h: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        if self.orientation == "vertical":
            x = int(round(frame_w * self.position_ratio))
            return (x, 0), (x, frame_h)
        y = int(round(frame_h * self.position_ratio))
        return (0, y), (frame_w, y)

    def _signed_distance(self, cx: float, cy: float, frame_w: int, frame_h: int) -> float:
        if self.orientation == "vertical":
            return cx - (frame_w * self.position_ratio)
        return cy - (frame_h * self.position_ratio)

    def _side(self, dist: float) -> int:
        if dist < -self.deadzone_px:
            return -1
        if dist > self.deadzone_px:
            return 1
        return 0

    def _estimate_speed(self, state: TrackState) -> Tuple[float, float]:
        if len(state.history) < 2:
            return 0.0, 0.0
        # Use up to ~10 frames span to smooth centroid jitter
        span = min(len(state.history), 10)
        x0, y0, t0 = state.history[-span]
        x1, y1, t1 = state.history[-1]
        dt = t1 - t0
        if dt <= 1e-4:
            return 0.0, 0.0
        dist_px = float(np.hypot(x1 - x0, y1 - y0))
        speed_px_s = dist_px / dt
        return speed_px_s, speed_px_s / self.px_per_meter

    def _direction_matches(self, prev_side: int, curr_side: int) -> Tuple[bool, str]:
        if self.orientation == "vertical":
            move = "right" if curr_side > prev_side else "left"
        else:
            move = "down" if curr_side > prev_side else "up"
        if self.direction == "any":
            return True, move
        return move == self.direction, move

    def influx_rate_per_min(self, current_time_s: float) -> float:
        """Compute rolling waste influx rate in items/minute."""
        cutoff = current_time_s - self.window_seconds
        while self.crossing_times and self.crossing_times[0] < cutoff:
            self.crossing_times.popleft()
        effective_window = max(self.min_window_seconds, min(current_time_s, self.window_seconds))
        if effective_window <= 0:
            return 0.0
        return (len(self.crossing_times) / effective_window) * 60.0

    def classify_severity(self, current_time_s: float) -> str:
        """Return Clean / Low / Moderate / Severe based on rolling influx rate."""
        rate = self.influx_rate_per_min(current_time_s)
        if rate >= float(self.thresholds.get("severe", 15)):
            return "Severe"
        if rate >= float(self.thresholds.get("moderate", 6)):
            return "Moderate"
        if rate >= float(self.thresholds.get("low", 1)):
            return "Low"
        return "Clean"

    @property
    def avg_speed_px_s(self) -> float:
        return float(np.mean(self.recent_speeds_px_s)) if self.recent_speeds_px_s else 0.0

    @property
    def avg_speed_m_s(self) -> float:
        return self.avg_speed_px_s / self.px_per_meter

    def update(
        self,
        detections: List[Tuple[int, float, float, float, float, str, float]],
        frame_w: int,
        frame_h: int,
        frame_idx: int,
        video_time_s: float,
    ) -> List[CrossingEvent]:
        """Update track states and emit any new validated tripwire crossings.

        detections: list of (track_id, x1, y1, x2, y2, class_name, confidence)
        """
        if self.flash_frames_left > 0:
            self.flash_frames_left -= 1

        new_events: List[CrossingEvent] = []
        for track_id, x1, y1, x2, y2, cls_name, conf in detections:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            state = self.tracks.get(track_id)
            if state is None:
                state = TrackState()
                self.tracks[track_id] = state

            state.history.append((cx, cy, video_time_s))
            state.class_votes[cls_name] += max(0.1, conf)
            # Majority weighted class vote reduces single-frame flicker (e.g. wrapper <-> bag)
            stable_class = state.class_votes.most_common(1)[0][0]
            state.last_class = stable_class
            state.last_conf = conf

            curr_side = self._side(self._signed_distance(cx, cy, frame_w, frame_h))
            if curr_side == 0:
                continue

            if state.last_side is None:
                state.last_side = curr_side
                continue

            if curr_side != state.last_side and track_id not in self.counted_ids:
                allowed, move_dir = self._direction_matches(state.last_side, curr_side)
                if allowed:
                    speed_px_s, speed_m_s = self._estimate_speed(state)
                    self.counted_ids.add(track_id)
                    self.total_count += 1
                    self.class_counts[stable_class] += 1
                    self.crossing_times.append(video_time_s)
                    if speed_px_s > 0:
                        self.recent_speeds_px_s.append(speed_px_s)
                    severity = self.classify_severity(video_time_s)
                    event = CrossingEvent(
                        frame_idx=frame_idx,
                        video_time_s=round(video_time_s, 3),
                        track_id=int(track_id),
                        class_name=stable_class,
                        confidence=round(float(conf), 4),
                        speed_px_s=round(speed_px_s, 2),
                        speed_m_s=round(speed_m_s, 3),
                        direction=move_dir,
                        total_count=self.total_count,
                        severity=severity,
                    )
                    self.events.append(event)
                    new_events.append(event)
                    self.flash_frames_left = 8

            state.last_side = curr_side

        return new_events

    def get_trail(self, track_id: int) -> List[Tuple[int, int]]:
        state = self.tracks.get(track_id)
        if not state:
            return []
        return [(int(x), int(y)) for x, y, _ in state.history]
