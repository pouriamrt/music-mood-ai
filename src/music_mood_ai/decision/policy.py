from __future__ import annotations

import enum
from dataclasses import dataclass, field

from music_mood_ai.decision.hysteresis import ShiftDetector
from music_mood_ai.ipc.messages import ControlEvent, DecisionReason, FusedMood


class PolicyState(enum.Enum):
    COLD_START = "COLD_START"
    STABLE = "STABLE"
    LOCKED = "LOCKED"


@dataclass
class Policy:
    cold_start_s: float
    magnitude_threshold: float
    stability_threshold: float
    min_inter_switch_s: float
    short_window_s: float
    mid_window_s: float
    long_window_s: float
    start_ts: float
    detection_paused: bool = False

    state: PolicyState = field(default=PolicyState.COLD_START, init=False)
    last_switch_ts: float | None = field(default=None, init=False)
    skip_pending: bool = field(default=False, init=False)
    lock_release_pending: bool = field(default=False, init=False)
    _detector: ShiftDetector = field(init=False)

    def __post_init__(self) -> None:
        self._detector = ShiftDetector(
            magnitude_threshold=self.magnitude_threshold,
            stability_threshold=self.stability_threshold,
            short_window_s=self.short_window_s,
            mid_window_s=self.mid_window_s,
            long_window_s=self.long_window_s,
        )

    def observe(self, mood: FusedMood) -> None:
        self._detector.observe(mood)

    def handle_control(self, ev: ControlEvent) -> None:
        if ev.kind == "lock_toggle":
            if self.state == PolicyState.LOCKED:
                self.state = PolicyState.STABLE
                self.lock_release_pending = True
            elif self.state == PolicyState.STABLE:
                self.state = PolicyState.LOCKED
        elif ev.kind == "skip":
            self.skip_pending = True
        elif ev.kind == "pause_detection":
            self.detection_paused = True
        elif ev.kind == "resume_detection":
            self.detection_paused = False

    def notify_track_finished(self, now: float) -> None:
        if self.state == PolicyState.LOCKED:
            self.state = PolicyState.STABLE
            self.lock_release_pending = True
        # Always allow next pick on track end regardless of cooldown
        self.last_switch_ts = None

    def next_decision(self, now: float) -> DecisionReason | None:
        if self.detection_paused:
            return None
        # Cold start
        if self.state == PolicyState.COLD_START:
            if now - self.start_ts >= self.cold_start_s:
                self.state = PolicyState.STABLE
                self.last_switch_ts = now
                return "cold_start"
            return None
        # User-driven events
        if self.skip_pending:
            self.skip_pending = False
            self.last_switch_ts = now
            return "user_skip"
        if self.lock_release_pending:
            self.lock_release_pending = False
            self.last_switch_ts = now
            return "user_lock_release"
        # Locked: no auto switches
        if self.state == PolicyState.LOCKED:
            return None
        # Stable: hysteresis-gated shift detection
        if (self.last_switch_ts is not None
                and (now - self.last_switch_ts) < self.min_inter_switch_s):
            return None
        if self._detector.shift_detected(now=now):
            self.last_switch_ts = now
            return "sustained_shift"
        return None
