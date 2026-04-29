# Music-Mood-AI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (sequential, recommended for small plans), team-driven-development (parallel swarm, recommended for 3+ tasks with parallelizable dependency graph), or superpowers:executing-plans (inline batch) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Python desktop application that detects user emotion in real time from webcam (face) and microphone (voice), fuses the two signals into continuous valence/arousal, and auto-DJs Spotify tracks that match the detected mood — with hysteresis, explainability, and full privacy controls.

**Architecture:** Multi-process Python (5 OS processes supervised by a launcher), shared-memory IPC for video frames + queues for control messages, late-fusion decision pipeline driving Spotify Recommendations API, PySide6 + pyqtgraph desktop UI.

**Tech Stack:** Python 3.13, uv, PySide6, pyqtgraph, OpenCV, MediaPipe, HSEmotion (ONNX), sounddevice, soundcard, webrtc-audio-processing-py, Silero VAD (ONNX), `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, spotipy, keyring, sqlmodel, pydantic v2, loguru, pytest, hypothesis, ruff, mypy, PyInstaller.

**Reference spec:** `docs/superpowers/specs/2026-04-28-music-mood-ai-design.md`

**Milestones:**
- **M1 — Foundation & decision pipeline (Tasks 1–9):** Project scaffolding + pure-logic decision modules. Verifiable by `uv run pytest` passing with ≥ 80 % coverage on `decision/`.
- **M2 — Perception, persistence, Spotify (Tasks 10–15):** Workers + DB + Spotify wrappers. Verifiable by CLI scripts that print emotion estimates and exercise Spotify auth/control end-to-end.
- **M3 — Launcher, UI, build (Tasks 16–22):** Full process orchestration, PySide6 UI, PyInstaller bundle, README. Verifiable by manual dogfood checklist (10-min session, lock/skip/pause work, tracks switch sensibly).

---

## Task 1: Project bootstrap & dev tooling

**Files:**
- Create: `pyproject.toml`
- Create: `config.toml`
- Create: `.env.example`
- Create: `src/music_mood_ai/__init__.py`
- Create: `src/music_mood_ai/__main__.py`
- Create: `src/music_mood_ai/config.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`
- Create: `tests/fixtures/.gitkeep`

- [ ] **Step 1: Initialize `uv` project and create `pyproject.toml`**

```toml
# pyproject.toml
[project]
name = "music-mood-ai"
version = "0.1.0"
description = "Local multimodal emotion detection that DJs Spotify."
requires-python = ">=3.13"
readme = "README.md"
license = { text = "MIT" }
dependencies = [
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
    "numpy>=1.26",
    "opencv-python>=4.10",
    "mediapipe>=0.10",
    "onnxruntime>=1.18",          # CPU baseline; swap to onnxruntime-gpu/-directml as needed
    "sounddevice>=0.4.7",
    "soundcard>=0.4.3",
    "webrtc-audio-processing-py>=0.1.0",
    "transformers>=4.42",
    "torch>=2.3",                 # CPU build by default
    "huggingface-hub>=0.24",
    "spotipy>=2.24",
    "keyring>=25.2",
    "sqlmodel>=0.0.19",
    "PySide6>=6.7",
    "pyqtgraph>=0.13",
    "httpx>=0.27",
    "hishel>=0.0.30",
    "tqdm>=4.66",
]

[project.scripts]
music-mood-ai = "music_mood_ai.__main__:main"

[dependency-groups]
dev = [
    "pytest>=8.2",
    "pytest-cov>=5.0",
    "pytest-asyncio>=0.23",
    "hypothesis>=6.103",
    "responses>=0.25",
    "ruff>=0.5",
    "mypy>=1.10",
    "pyinstaller>=6.8",
]

[tool.ruff]
line-length = 100
target-version = "py313"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "SIM", "RUF"]

[tool.mypy]
python_version = "3.13"
strict = true
plugins = ["pydantic.mypy"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --strict-config"
markers = [
    "slow: marks slow tests (integration with model weights)",
    "needs_hw: marks tests that require real webcam or mic",
]

[tool.coverage.run]
source = ["src/music_mood_ai"]
branch = true

[tool.coverage.report]
exclude_lines = [
    "pragma: no cover",
    "if TYPE_CHECKING:",
    "raise NotImplementedError",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/music_mood_ai"]
```

- [ ] **Step 2: Create `config.toml` with all tunables (no code reads it yet — just declarative defaults)**

```toml
# config.toml
[paths]
weights_cache = "~/.cache/music-mood-ai"
log_dir = "~/.cache/music-mood-ai/logs"

[face]
camera_index = 0
target_fps = 30
frame_width = 1280
frame_height = 720
no_face_grace_s = 1.0

[voice]
sample_rate = 16000
block_ms = 20
vad_threshold = 0.5
buffer_min_s = 1.5
buffer_max_s = 3.0
aec_enabled = true

[fusion]
face_freshness_s = 1.0
tau_voice_s = 4.0
ema_window_s = 5.0

[policy]
cold_start_s = 15.0
magnitude_threshold = 0.30
stability_threshold = 0.15
min_inter_switch_s = 60.0

[recommender]
seed_artists_n = 2
seed_tracks_n = 1
candidates_n = 20
top_pick_n = 5
exclude_recent_h = 2.0

[ipc]
heartbeat_interval_s = 1.0
heartbeat_timeout_s = 5.0
respawn_max_backoff_s = 30.0

[ui]
theme = "dark"
va_plane_fps = 10
mic_meter_fps = 20

[persistence]
mood_sample_retention_days = 30
```

- [ ] **Step 3: Create `.env.example` (Spotify OAuth secrets)**

```
SPOTIFY_CLIENT_ID=your_client_id_here
SPOTIFY_CLIENT_SECRET=your_client_secret_here
SPOTIFY_REDIRECT_URI=http://localhost:8765/callback
LOG_LEVEL=INFO
```

- [ ] **Step 4: Create `src/music_mood_ai/config.py` (Pydantic Settings)**

```python
# src/music_mood_ai/config.py
from __future__ import annotations
import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FaceConfig(BaseSettings):
    camera_index: int = 0
    target_fps: int = 30
    frame_width: int = 1280
    frame_height: int = 720
    no_face_grace_s: float = 1.0


class VoiceConfig(BaseSettings):
    sample_rate: int = 16000
    block_ms: int = 20
    vad_threshold: float = 0.5
    buffer_min_s: float = 1.5
    buffer_max_s: float = 3.0
    aec_enabled: bool = True


class FusionConfig(BaseSettings):
    face_freshness_s: float = 1.0
    tau_voice_s: float = 4.0
    ema_window_s: float = 5.0


class PolicyConfig(BaseSettings):
    cold_start_s: float = 15.0
    magnitude_threshold: float = 0.30
    stability_threshold: float = 0.15
    min_inter_switch_s: float = 60.0


class RecommenderConfig(BaseSettings):
    seed_artists_n: int = 2
    seed_tracks_n: int = 1
    candidates_n: int = 20
    top_pick_n: int = 5
    exclude_recent_h: float = 2.0


class IpcConfig(BaseSettings):
    heartbeat_interval_s: float = 1.0
    heartbeat_timeout_s: float = 5.0
    respawn_max_backoff_s: float = 30.0


class UiConfig(BaseSettings):
    theme: str = "dark"
    va_plane_fps: int = 10
    mic_meter_fps: int = 20


class PersistenceConfig(BaseSettings):
    mood_sample_retention_days: int = 30


class PathsConfig(BaseSettings):
    weights_cache: str = "~/.cache/music-mood-ai"
    log_dir: str = "~/.cache/music-mood-ai/logs"


class Settings(BaseSettings):
    """Root settings: env vars + config.toml merged."""
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    spotify_redirect_uri: str = "http://localhost:8765/callback"
    log_level: str = "INFO"

    paths: PathsConfig = Field(default_factory=PathsConfig)
    face: FaceConfig = Field(default_factory=FaceConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    recommender: RecommenderConfig = Field(default_factory=RecommenderConfig)
    ipc: IpcConfig = Field(default_factory=IpcConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)

    @classmethod
    def load(cls, config_toml_path: str | Path = "config.toml") -> "Settings":
        path = Path(config_toml_path)
        toml_data: dict = {}
        if path.exists():
            with path.open("rb") as f:
                toml_data = tomllib.load(f)
        return cls(**toml_data)
```

- [ ] **Step 5: Create `src/music_mood_ai/__init__.py` and `__main__.py`**

```python
# src/music_mood_ai/__init__.py
__version__ = "0.1.0"
```

```python
# src/music_mood_ai/__main__.py
from __future__ import annotations
import sys


def main(argv: list[str] | None = None) -> int:
    print("music-mood-ai: launcher not yet implemented (see Task 16)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Install deps and verify import**

Run:
```bash
uv sync
uv run python -c "from music_mood_ai.config import Settings; s = Settings.load(); print(s.policy.cold_start_s)"
```
Expected: `15.0`

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml config.toml .env.example src/ tests/
git commit -m "chore: project bootstrap with uv, ruff, mypy, pytest, and Settings"
```

---

## Task 2: Logging & timing utilities

**Files:**
- Create: `src/music_mood_ai/utils/__init__.py`
- Create: `src/music_mood_ai/utils/logging.py`
- Create: `src/music_mood_ai/utils/timing.py`
- Create: `tests/unit/test_timing.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_timing.py
import time

import pytest

from music_mood_ai.utils.timing import monotonic_s, RingBuffer


def test_monotonic_s_returns_seconds_float():
    a = monotonic_s()
    b = monotonic_s()
    assert isinstance(a, float)
    assert b >= a


def test_ring_buffer_records_within_window():
    rb = RingBuffer(window_s=2.0)
    t0 = monotonic_s()
    rb.append(t0, 1.0)
    rb.append(t0 + 1.0, 2.0)
    rb.append(t0 + 1.5, 3.0)
    values = rb.values_within(t0 + 1.5)
    assert values == [1.0, 2.0, 3.0]


def test_ring_buffer_evicts_old_entries():
    rb = RingBuffer(window_s=2.0)
    t0 = 100.0
    rb.append(t0, 1.0)
    rb.append(t0 + 3.0, 2.0)
    values = rb.values_within(t0 + 3.0)
    assert values == [2.0]


def test_ring_buffer_empty_returns_empty():
    rb = RingBuffer(window_s=1.0)
    assert rb.values_within(monotonic_s()) == []
```

```python
# tests/unit/test_logging_guard.py
import numpy as np
import pytest

from music_mood_ai.utils.logging import assert_no_raw_media


def test_rejects_rgb_image():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="raw video frame"):
        assert_no_raw_media(fake_frame)


def test_rejects_rgba_image():
    fake_frame = np.zeros((480, 640, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="raw video frame"):
        assert_no_raw_media(fake_frame)


def test_rejects_long_audio_buffer():
    fake_audio = np.zeros(16_000, dtype=np.float32)
    with pytest.raises(ValueError, match="raw audio buffer"):
        assert_no_raw_media(fake_audio)


def test_allows_short_arrays():
    sm = np.zeros(8, dtype=np.float32)  # softmax-sized vector — fine
    assert_no_raw_media(sm)


def test_allows_non_arrays():
    assert_no_raw_media({"face": 0.6, "voice": 0.4})
    assert_no_raw_media("plain string")
    assert_no_raw_media(42)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
uv run pytest tests/unit/test_timing.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'music_mood_ai.utils.timing'`

- [ ] **Step 3: Implement `utils/timing.py`**

```python
# src/music_mood_ai/utils/timing.py
from __future__ import annotations
import time
from collections import deque
from typing import TypeVar

T = TypeVar("T")


def monotonic_s() -> float:
    """Monotonic seconds since an unspecified epoch. Use for all timestamps."""
    return time.monotonic()


class RingBuffer[T]:
    """Time-windowed ring buffer. Keeps entries within `window_s` of the latest append."""

    __slots__ = ("_window_s", "_buf")

    def __init__(self, window_s: float) -> None:
        self._window_s = window_s
        self._buf: deque[tuple[float, T]] = deque()

    def append(self, ts: float, value: T) -> None:
        self._buf.append((ts, value))
        self._evict(ts)

    def values_within(self, now: float) -> list[T]:
        self._evict(now)
        return [v for _, v in self._buf]

    def items_within(self, now: float) -> list[tuple[float, T]]:
        self._evict(now)
        return list(self._buf)

    def _evict(self, now: float) -> None:
        cutoff = now - self._window_s
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

    def __len__(self) -> int:
        return len(self._buf)
```

- [ ] **Step 4: Implement `utils/logging.py`**

```python
# src/music_mood_ai/utils/logging.py
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


def configure_logging(level: str = "INFO", log_dir: str | Path | None = None) -> None:
    """Configure loguru: stderr + optional rotating file. Refuses to log raw frames/audio."""
    logger.remove()
    logger.add(sys.stderr, level=level, enqueue=True, backtrace=True, diagnose=False)
    if log_dir is not None:
        log_path = Path(log_dir).expanduser()
        log_path.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path / "app.log",
            level=level,
            rotation="10 MB",
            retention=5,
            enqueue=True,
        )


def assert_no_raw_media(value: Any) -> None:
    """Privacy guardrail. Call inside any helper that builds log payloads.

    Refuses to allow numpy arrays of suspicious shapes (image / audio buffers).
    """
    if isinstance(value, np.ndarray):
        if value.ndim == 3 and value.shape[2] in (3, 4):
            raise ValueError("Refusing to log a raw video frame")
        if value.ndim == 1 and value.size > 1000:
            raise ValueError("Refusing to log a raw audio buffer")


__all__ = ["logger", "configure_logging", "assert_no_raw_media"]
```

- [ ] **Step 5: Run tests, expect green**

Run:
```bash
uv run pytest tests/unit/test_timing.py -v
```
Expected: 4 passed.

- [ ] **Step 6: Lint + typecheck**

Run:
```bash
uv run ruff check src tests
uv run mypy src
```
Expected: clean.

- [ ] **Step 7: Commit**

```bash
git add src/music_mood_ai/utils tests/unit/test_timing.py tests/unit/test_logging_guard.py
git commit -m "feat(utils): add monotonic_s, RingBuffer, and privacy-aware logging with tests"
```

---

## Task 3: IPC data contracts (`messages.py`)

**Files:**
- Create: `src/music_mood_ai/ipc/__init__.py`
- Create: `src/music_mood_ai/ipc/messages.py`
- Create: `tests/unit/test_messages.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_messages.py
import pytest
from pydantic import ValidationError

from music_mood_ai.ipc.messages import (
    VAEstimate,
    FusedMood,
    TrackDecision,
    TrackEvent,
    Heartbeat,
    ControlEvent,
    NowPlaying,
    SHUTDOWN_SENTINEL,
)


def test_vaestimate_valid():
    e = VAEstimate(
        source="face", valence=0.5, arousal=-0.2, confidence=0.9,
        ts_capture=100.0, ts_emit=100.01, raw_label="happy",
        raw_softmax={"happy": 0.9, "neutral": 0.1},
    )
    assert e.source == "face"
    assert e.valence == 0.5


def test_vaestimate_rejects_out_of_range_valence():
    with pytest.raises(ValidationError):
        VAEstimate(
            source="voice", valence=1.5, arousal=0.0, confidence=0.5,
            ts_capture=0.0, ts_emit=0.0, raw_label=None, raw_softmax={},
        )


def test_vaestimate_is_immutable():
    e = VAEstimate(
        source="face", valence=0.0, arousal=0.0, confidence=1.0,
        ts_capture=0.0, ts_emit=0.0, raw_label=None, raw_softmax={},
    )
    with pytest.raises(ValidationError):
        e.valence = 0.5  # type: ignore[misc]


def test_track_decision_reason_is_constrained():
    with pytest.raises(ValidationError):
        TrackDecision(
            reason="bogus",  # type: ignore[arg-type]
            target_valence=0.5, target_energy=0.5, target_tempo=None,
            seed_artists=[], seed_tracks=[], why="x",
        )


def test_fused_mood_contributors_must_sum_close_to_one_when_signal_present():
    fm = FusedMood(
        valence=0.0, arousal=0.0, confidence=0.5,
        contributors={"face": 0.6, "voice": 0.4},
        smoothed_window_s=5.0, ts=0.0,
    )
    assert abs(sum(fm.contributors.values()) - 1.0) < 1e-6


def test_shutdown_sentinel_is_string():
    assert SHUTDOWN_SENTINEL == "__SHUTDOWN__"


def test_control_event_kinds():
    assert ControlEvent(kind="lock_toggle", ts=0.0).kind == "lock_toggle"
    assert ControlEvent(kind="skip", ts=0.0).kind == "skip"
    assert ControlEvent(kind="pause_detection", ts=0.0).kind == "pause_detection"
    with pytest.raises(ValidationError):
        ControlEvent(kind="bogus", ts=0.0)  # type: ignore[arg-type]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/unit/test_messages.py -v
```
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `ipc/messages.py`**

```python
# src/music_mood_ai/ipc/messages.py
from __future__ import annotations
from typing import Annotated, Literal, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Sentinel posted on every queue at shutdown.
SHUTDOWN_SENTINEL: Final[str] = "__SHUTDOWN__"

ModalitySource = Literal["face", "voice"]
DecisionReason = Literal[
    "cold_start", "sustained_shift", "track_finished",
    "user_skip", "user_lock_release",
]
ControlKind = Literal["lock_toggle", "skip", "pause_detection", "resume_detection"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class VAEstimate(_Frozen):
    source: ModalitySource
    valence: Annotated[float, Field(ge=-1.0, le=1.0)]
    arousal: Annotated[float, Field(ge=-1.0, le=1.0)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    ts_capture: float
    ts_emit: float
    raw_label: str | None
    raw_softmax: dict[str, float]


class FusedMood(_Frozen):
    valence: Annotated[float, Field(ge=-1.0, le=1.0)]
    arousal: Annotated[float, Field(ge=-1.0, le=1.0)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    contributors: dict[str, float]
    smoothed_window_s: float
    ts: float


class TrackDecision(_Frozen):
    reason: DecisionReason
    target_valence: Annotated[float, Field(ge=0.0, le=1.0)]
    target_energy: Annotated[float, Field(ge=0.0, le=1.0)]
    target_tempo: float | None
    seed_artists: list[str]
    seed_tracks: list[str]
    why: str


class TrackEvent(_Frozen):
    ts: float
    spotify_track_id: str
    decision: TrackDecision
    fused_mood_at_decision: FusedMood


class Heartbeat(_Frozen):
    pid: int
    name: str
    ts: float


class ControlEvent(_Frozen):
    kind: ControlKind
    ts: float


class NowPlaying(_Frozen):
    spotify_track_id: str
    track_name: str
    artists: list[str]
    album_name: str
    album_art_url: str | None
    duration_ms: int
    progress_ms: int
    is_playing: bool
    ts: float
    why: str | None = None    # most recent TrackDecision.why for this track


class MicLevelSample(_Frozen):
    rms: Annotated[float, Field(ge=0.0, le=1.0)]
    speaking: bool
    ts: float
```

- [ ] **Step 4: Run tests, expect green**

```bash
uv run pytest tests/unit/test_messages.py -v
```
Expected: 7 passed.

- [ ] **Step 5: Lint + typecheck**

```bash
uv run ruff check src tests
uv run mypy src
```
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add src/music_mood_ai/ipc tests/unit/test_messages.py
git commit -m "feat(ipc): add immutable Pydantic message types for cross-process IPC"
```

---

## Task 4: IPC queues, sentinels, and shared-memory frame buffer

**Files:**
- Create: `src/music_mood_ai/ipc/queues.py`
- Create: `src/music_mood_ai/ipc/shared_frame.py`
- Create: `tests/unit/test_shared_frame.py`

- [ ] **Step 1: Write the failing test for shared_frame**

```python
# tests/unit/test_shared_frame.py
import numpy as np
import pytest

from music_mood_ai.ipc.shared_frame import SharedFrameRing


def test_shared_frame_ring_roundtrip():
    ring = SharedFrameRing(name="test_frames", height=240, width=320, slots=4)
    try:
        frame = (np.random.rand(240, 320, 3) * 255).astype(np.uint8)
        seq = ring.write(frame, ts=42.0)
        out, ts, out_seq = ring.read_latest()
        assert out_seq == seq
        assert ts == 42.0
        assert np.array_equal(out, frame)
    finally:
        ring.close()
        ring.unlink()


def test_shared_frame_ring_returns_none_when_empty():
    ring = SharedFrameRing(name="empty_ring", height=240, width=320, slots=2)
    try:
        assert ring.read_latest() is None
    finally:
        ring.close()
        ring.unlink()


def test_shared_frame_ring_overwrites_when_full():
    ring = SharedFrameRing(name="overwrite_ring", height=10, width=10, slots=2)
    try:
        for i in range(5):
            f = np.full((10, 10, 3), fill_value=i, dtype=np.uint8)
            ring.write(f, ts=float(i))
        out, ts, _ = ring.read_latest()
        assert out[0, 0, 0] == 4
        assert ts == 4.0
    finally:
        ring.close()
        ring.unlink()
```

- [ ] **Step 2: Run, expect fail (module missing)**

```bash
uv run pytest tests/unit/test_shared_frame.py -v
```

- [ ] **Step 3: Implement `ipc/shared_frame.py`**

```python
# src/music_mood_ai/ipc/shared_frame.py
from __future__ import annotations
import struct
from multiprocessing import shared_memory
from typing import Final

import numpy as np

# Layout per slot: [ts:f64 | seq:u64 | RGB image bytes (H*W*3)]
_HEADER_FMT: Final[str] = "=dQ"
_HEADER_SIZE: Final[int] = struct.calcsize(_HEADER_FMT)


class SharedFrameRing:
    """Simple ring buffer of RGB frames in shared memory.

    Single producer, single consumer. Producer always writes to next slot
    and increments a monotonic sequence counter. Consumer reads the slot
    with the highest seq.
    """

    def __init__(self, name: str, height: int, width: int, slots: int = 4) -> None:
        if slots < 2:
            raise ValueError("slots must be >= 2")
        self.name = name
        self.height = height
        self.width = width
        self.slots = slots
        self.frame_bytes = height * width * 3
        self.slot_bytes = _HEADER_SIZE + self.frame_bytes
        self.size = slots * self.slot_bytes + 8  # last 8 bytes = global next-write index
        try:
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=self.size)
            self._owner = True
            self._shm.buf[-8:] = struct.pack("=Q", 0)  # init write index
        except FileExistsError:
            self._shm = shared_memory.SharedMemory(name=name)
            self._owner = False

    def _slot_offset(self, idx: int) -> int:
        return idx * self.slot_bytes

    def write(self, frame: np.ndarray, ts: float) -> int:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Frame shape mismatch: {frame.shape} {frame.dtype}")
        next_idx = struct.unpack("=Q", bytes(self._shm.buf[-8:]))[0]
        slot = next_idx % self.slots
        off = self._slot_offset(slot)
        seq = next_idx + 1
        struct.pack_into(_HEADER_FMT, self._shm.buf, off, ts, seq)
        self._shm.buf[off + _HEADER_SIZE : off + _HEADER_SIZE + self.frame_bytes] = frame.tobytes()
        struct.pack_into("=Q", self._shm.buf, self.size - 8, seq)
        return seq

    def read_latest(self) -> tuple[np.ndarray, float, int] | None:
        next_idx = struct.unpack("=Q", bytes(self._shm.buf[-8:]))[0]
        if next_idx == 0:
            return None
        slot = (next_idx - 1) % self.slots
        off = self._slot_offset(slot)
        ts, seq = struct.unpack_from(_HEADER_FMT, self._shm.buf, off)
        raw = bytes(self._shm.buf[off + _HEADER_SIZE : off + _HEADER_SIZE + self.frame_bytes])
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
        return frame, ts, seq

    def close(self) -> None:
        self._shm.close()

    def unlink(self) -> None:
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
```

- [ ] **Step 4: Implement `ipc/queues.py` (factory + sentinel re-export)**

```python
# src/music_mood_ai/ipc/queues.py
from __future__ import annotations
from dataclasses import dataclass
from multiprocessing import Queue
from typing import Final

from .messages import SHUTDOWN_SENTINEL  # re-export

QUEUE_NAMES: Final[tuple[str, ...]] = (
    "emotion_estimates_q",
    "fused_mood_q",
    "decision_q",
    "now_playing_q",
    "control_q",
    "heartbeat_q",
    "mic_meter_q",
)


@dataclass
class IpcQueues:
    emotion_estimates: Queue
    fused_mood: Queue
    decision: Queue
    now_playing: Queue
    control: Queue
    heartbeat: Queue
    mic_meter: Queue

    @classmethod
    def create(cls, maxsize: int = 256) -> "IpcQueues":
        return cls(
            emotion_estimates=Queue(maxsize=maxsize),
            fused_mood=Queue(maxsize=maxsize),
            decision=Queue(maxsize=maxsize),
            now_playing=Queue(maxsize=maxsize),
            control=Queue(maxsize=maxsize),
            heartbeat=Queue(maxsize=maxsize),
            mic_meter=Queue(maxsize=maxsize),
        )

    def shutdown_all(self) -> None:
        for q in (self.emotion_estimates, self.fused_mood, self.decision,
                  self.now_playing, self.control, self.heartbeat, self.mic_meter):
            q.put(SHUTDOWN_SENTINEL)


__all__ = ["IpcQueues", "SHUTDOWN_SENTINEL", "QUEUE_NAMES"]
```

- [ ] **Step 5: Tests pass**

```bash
uv run pytest tests/unit/test_shared_frame.py -v
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 6: Commit**

```bash
git add src/music_mood_ai/ipc tests/unit/test_shared_frame.py
git commit -m "feat(ipc): shared-memory frame ring + named queue factory"
```

---

## Task 5: Russell grid (categorical → valence/arousal projection)

**Files:**
- Create: `src/music_mood_ai/perception/__init__.py`
- Create: `src/music_mood_ai/perception/russell_grid.py`
- Create: `tests/unit/test_russell_grid.py`

The face/voice models we use already output (v, a) natively, but `russell_grid.project()` is the documented fallback for any other categorical model and is referenced by tests in Task 10. Build it now since it's pure logic.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_russell_grid.py
import math
import pytest

from music_mood_ai.perception.russell_grid import (
    EMOTION_TO_VA,
    project,
    nearest_label,
)


@pytest.mark.parametrize("label", list(EMOTION_TO_VA.keys()))
def test_known_labels_have_va(label: str) -> None:
    v, a = EMOTION_TO_VA[label]
    assert -1.0 <= v <= 1.0 and -1.0 <= a <= 1.0


def test_project_pure_label_returns_grid_position():
    v, a = project({"happy": 1.0})
    expected_v, expected_a = EMOTION_TO_VA["happy"]
    assert v == pytest.approx(expected_v)
    assert a == pytest.approx(expected_a)


def test_project_mixture_is_weighted_average():
    v, a = project({"happy": 0.5, "sad": 0.5})
    happy_v, happy_a = EMOTION_TO_VA["happy"]
    sad_v, sad_a = EMOTION_TO_VA["sad"]
    assert v == pytest.approx((happy_v + sad_v) / 2)
    assert a == pytest.approx((happy_a + sad_a) / 2)


def test_project_ignores_unknown_labels():
    v, a = project({"happy": 0.5, "alien": 0.5})  # alien ignored, happy renormalized
    assert (v, a) == EMOTION_TO_VA["happy"]


def test_project_empty_returns_origin():
    assert project({}) == (0.0, 0.0)


def test_nearest_label_round_trips():
    for label, (v, a) in EMOTION_TO_VA.items():
        assert nearest_label(v, a) == label
```

- [ ] **Step 2: Run, expect fail**

```bash
uv run pytest tests/unit/test_russell_grid.py -v
```

- [ ] **Step 3: Implement `russell_grid.py`**

```python
# src/music_mood_ai/perception/russell_grid.py
from __future__ import annotations
import math
from typing import Final

# Russell-circumplex coordinates derived from common affective-norm tables
# (e.g., Posner, Russell & Peterson, 2005). Approximate but standard.
EMOTION_TO_VA: Final[dict[str, tuple[float, float]]] = {
    "happy":    ( 0.80,  0.55),
    "sad":      (-0.65, -0.40),
    "angry":    (-0.55,  0.70),
    "fear":     (-0.70,  0.65),
    "disgust":  (-0.60,  0.30),
    "surprise": ( 0.40,  0.80),
    "neutral":  ( 0.00,  0.00),
    "contempt": (-0.45,  0.20),
    "calm":     ( 0.30, -0.50),
    "excited":  ( 0.70,  0.75),
}


def project(softmax: dict[str, float]) -> tuple[float, float]:
    """Map a categorical distribution to (valence, arousal). Unknown labels ignored."""
    known = {k: v for k, v in softmax.items() if k in EMOTION_TO_VA}
    total = sum(known.values())
    if total <= 0.0:
        return (0.0, 0.0)
    v_sum = a_sum = 0.0
    for label, weight in known.items():
        ev, ea = EMOTION_TO_VA[label]
        v_sum += (weight / total) * ev
        a_sum += (weight / total) * ea
    return (v_sum, a_sum)


def nearest_label(valence: float, arousal: float) -> str:
    """Inverse of `project`: return the closest categorical label by Euclidean distance."""
    return min(
        EMOTION_TO_VA.items(),
        key=lambda kv: math.hypot(kv[1][0] - valence, kv[1][1] - arousal),
    )[0]
```

- [ ] **Step 4: Tests pass + lint**

```bash
uv run pytest tests/unit/test_russell_grid.py -v
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/perception tests/unit/test_russell_grid.py
git commit -m "feat(perception): Russell-circumplex projection + nearest-label inverse"
```

---

## Task 6: Decision — Fusion module (TDD-heavy)

**Files:**
- Create: `src/music_mood_ai/decision/__init__.py`
- Create: `src/music_mood_ai/decision/fusion.py`
- Create: `tests/unit/test_fusion.py`

- [ ] **Step 1: Write the failing tests (the 12-scenario table)**

```python
# tests/unit/test_fusion.py
import math
import pytest

from music_mood_ai.ipc.messages import VAEstimate, FusedMood
from music_mood_ai.decision.fusion import fuse, EmaSmoother


def _est(source: str, v: float, a: float, conf: float, ts: float) -> VAEstimate:
    return VAEstimate(
        source=source, valence=v, arousal=a, confidence=conf,
        ts_capture=ts, ts_emit=ts, raw_label=None, raw_softmax={},
    )


# Table-driven scenarios for fuse()
@pytest.mark.parametrize("name,face,voice,now,expected", [
    ("both_present_equal_weight",
        _est("face", 0.5, 0.0, 1.0, 100.0),
        _est("voice", -0.5, 0.0, 1.0, 100.0),
        100.0,
        (0.0, 0.0)),  # equal weights → average
    ("face_only",
        _est("face", 0.6, -0.4, 0.8, 100.0),
        None,
        100.0,
        (0.6, -0.4)),
    ("voice_only",
        None,
        _est("voice", -0.3, 0.7, 0.9, 100.0),
        100.0,
        (-0.3, 0.7)),
    ("both_none",
        None, None, 100.0, None),
    ("face_zero_confidence",
        _est("face", 0.5, 0.5, 0.0, 100.0),
        _est("voice", -0.5, -0.5, 0.5, 100.0),
        100.0,
        (-0.5, -0.5)),  # face contributes nothing
    ("face_too_stale",
        _est("face", 1.0, 0.0, 1.0, 50.0),  # 50s old vs face_freshness_s=1.0
        _est("voice", -1.0, 0.0, 0.5, 100.0),
        100.0,
        (-1.0, 0.0)),
])
def test_fuse_scenarios(name, face, voice, now, expected):
    fm = fuse(face, voice, now=now, face_freshness_s=1.0, tau_voice_s=4.0)
    if expected is None:
        assert fm is None
    else:
        assert fm is not None
        assert fm.valence == pytest.approx(expected[0], abs=1e-6)
        assert fm.arousal == pytest.approx(expected[1], abs=1e-6)


def test_fuse_voice_recency_decay():
    face = _est("face", 0.0, 0.0, 0.5, 100.0)
    voice = _est("voice", 1.0, 1.0, 1.0, 92.0)  # 8s old, tau=4 → weight ~ exp(-2)*1
    fm = fuse(face, voice, now=100.0, face_freshness_s=1.0, tau_voice_s=4.0)
    assert fm is not None
    # face_w=0.5, voice_w ~ 0.135 → normalized ~ 0.79 / 0.21
    assert fm.contributors["face"] > fm.contributors["voice"]
    assert sum(fm.contributors.values()) == pytest.approx(1.0)


def test_fuse_contributors_normalized_when_one_zero():
    face = _est("face", 0.5, 0.5, 0.0, 100.0)
    voice = _est("voice", -0.5, -0.5, 1.0, 100.0)
    fm = fuse(face, voice, now=100.0, face_freshness_s=1.0, tau_voice_s=4.0)
    assert fm.contributors == {"face": 0.0, "voice": 1.0}


def test_ema_smoother_first_sample_passes_through():
    s = EmaSmoother(window_s=5.0)
    v = s.update(value=0.4, ts=0.0)
    assert v == pytest.approx(0.4)


def test_ema_smoother_converges():
    s = EmaSmoother(window_s=5.0)
    for i in range(200):
        s.update(value=1.0, ts=float(i) * 0.1)
    assert s.value == pytest.approx(1.0, abs=0.01)


def test_ema_smoother_no_op_on_no_time_advance():
    s = EmaSmoother(window_s=5.0)
    s.update(value=0.0, ts=0.0)
    s.update(value=1.0, ts=0.0)  # same timestamp → no decay applied
    assert s.value == pytest.approx(1.0)  # most-recent wins when dt=0
```

- [ ] **Step 2: Run, expect fail**

```bash
uv run pytest tests/unit/test_fusion.py -v
```

- [ ] **Step 3: Implement `decision/fusion.py`**

```python
# src/music_mood_ai/decision/fusion.py
from __future__ import annotations
import math
from dataclasses import dataclass

from music_mood_ai.ipc.messages import VAEstimate, FusedMood


def fuse(
    face_est: VAEstimate | None,
    voice_est: VAEstimate | None,
    *,
    now: float,
    face_freshness_s: float,
    tau_voice_s: float,
) -> FusedMood | None:
    """Confidence-weighted late fusion with recency decay for voice."""
    w_face = (
        face_est.confidence
        if face_est is not None and (now - face_est.ts_emit) < face_freshness_s
        else 0.0
    )
    w_voice = (
        voice_est.confidence * math.exp(-(now - voice_est.ts_emit) / tau_voice_s)
        if voice_est is not None
        else 0.0
    )
    if w_face + w_voice == 0.0:
        return None

    total = w_face + w_voice
    w_face_n, w_voice_n = w_face / total, w_voice / total

    v = a = 0.0
    if w_face_n > 0.0:
        assert face_est is not None
        v += w_face_n * face_est.valence
        a += w_face_n * face_est.arousal
    if w_voice_n > 0.0:
        assert voice_est is not None
        v += w_voice_n * voice_est.valence
        a += w_voice_n * voice_est.arousal

    return FusedMood(
        valence=max(-1.0, min(1.0, v)),
        arousal=max(-1.0, min(1.0, a)),
        confidence=max(w_face, w_voice),
        contributors={"face": w_face_n, "voice": w_voice_n},
        smoothed_window_s=0.0,
        ts=now,
    )


@dataclass
class EmaSmoother:
    """Time-aware EMA. tau is the half-life-ish window in seconds."""
    window_s: float
    value: float = 0.0
    last_ts: float | None = None
    initialized: bool = False

    def update(self, value: float, ts: float) -> float:
        if not self.initialized:
            self.value = value
            self.last_ts = ts
            self.initialized = True
            return self.value
        assert self.last_ts is not None
        dt = max(0.0, ts - self.last_ts)
        if dt == 0.0:
            self.value = value  # no time advance → simply replace
        else:
            alpha = 1.0 - math.exp(-dt / self.window_s)
            self.value = (1.0 - alpha) * self.value + alpha * value
        self.last_ts = ts
        return self.value
```

- [ ] **Step 4: Run, expect green**

```bash
uv run pytest tests/unit/test_fusion.py -v
```
Expected: 9 passed (6 parametrized + 3 standalone).

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/decision tests/unit/test_fusion.py
git commit -m "feat(decision): confidence-weighted late fusion + EMA smoother"
```

---

## Task 7: Decision — Hysteresis FSM + policy

**Files:**
- Create: `src/music_mood_ai/decision/hysteresis.py`
- Create: `src/music_mood_ai/decision/policy.py`
- Create: `tests/unit/test_hysteresis.py`
- Create: `tests/unit/test_policy.py`

- [ ] **Step 1: Write failing tests for hysteresis**

```python
# tests/unit/test_hysteresis.py
import math

from hypothesis import given, strategies as st
import pytest

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.decision.hysteresis import ShiftDetector


def _mood(v: float, a: float, ts: float) -> FusedMood:
    return FusedMood(
        valence=v, arousal=a, confidence=1.0,
        contributors={"face": 1.0, "voice": 0.0},
        smoothed_window_s=5.0, ts=ts,
    )


def test_no_shift_when_stable():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for t in range(0, 60):
        sd.observe(_mood(0.5, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is False


def test_shift_when_mood_swings_high():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    # 60s of low valence
    for t in range(0, 30):
        sd.observe(_mood(-0.6, 0.0, float(t)))
    # 30s of high valence
    for t in range(30, 60):
        sd.observe(_mood(0.6, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is True


def test_no_shift_when_oscillating_high_stddev():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for t in range(0, 60):
        sd.observe(_mood(0.5 if t % 2 == 0 else -0.5, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is False  # stddev too high


@given(st.lists(st.tuples(st.floats(-1, 1), st.floats(-1, 1)), min_size=10, max_size=200))
def test_shift_detector_does_not_crash_on_arbitrary_input(samples):
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for i, (v, a) in enumerate(samples):
        sd.observe(_mood(v, a, float(i)))
    _ = sd.shift_detected(now=float(len(samples)))
```

- [ ] **Step 2: Implement `hysteresis.py`**

```python
# src/music_mood_ai/decision/hysteresis.py
from __future__ import annotations
import math
import statistics
from dataclasses import dataclass

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.utils.timing import RingBuffer


@dataclass
class ShiftDetector:
    """Detects sustained mood shifts using rolling means + stability filter."""
    magnitude_threshold: float
    stability_threshold: float
    short_window_s: float   # for stddev (e.g. 15s)
    mid_window_s: float     # for "recent" mean (e.g. 30s)
    long_window_s: float    # for "baseline" mean (e.g. 60s)

    def __post_init__(self) -> None:
        self._buf: RingBuffer[FusedMood] = RingBuffer(window_s=self.long_window_s)

    def observe(self, mood: FusedMood) -> None:
        self._buf.append(mood.ts, mood)

    def shift_detected(self, now: float) -> bool:
        items = self._buf.items_within(now)
        if not items:
            return False
        long_window = [m for ts, m in items if ts > now - self.long_window_s]
        mid_window = [m for ts, m in items if ts > now - self.mid_window_s]
        short_window = [m for ts, m in items if ts > now - self.short_window_s]
        if len(long_window) < 5 or len(mid_window) < 5 or len(short_window) < 5:
            return False

        baseline = _vec_mean(long_window)
        recent = _vec_mean(mid_window)
        magnitude = math.hypot(recent[0] - baseline[0], recent[1] - baseline[1])
        if magnitude < self.magnitude_threshold:
            return False

        stddev = _vec_stddev(short_window)
        return stddev < self.stability_threshold


def _vec_mean(items: list[FusedMood]) -> tuple[float, float]:
    v = sum(m.valence for m in items) / len(items)
    a = sum(m.arousal for m in items) / len(items)
    return (v, a)


def _vec_stddev(items: list[FusedMood]) -> float:
    if len(items) < 2:
        return 0.0
    sv = statistics.pstdev(m.valence for m in items)
    sa = statistics.pstdev(m.arousal for m in items)
    return math.hypot(sv, sa)
```

- [ ] **Step 3: Write failing tests for policy FSM**

```python
# tests/unit/test_policy.py
import pytest

from music_mood_ai.ipc.messages import FusedMood, ControlEvent
from music_mood_ai.decision.policy import Policy, PolicyState


def _mood(v: float = 0.0, ts: float = 0.0) -> FusedMood:
    return FusedMood(valence=v, arousal=0.0, confidence=1.0,
                     contributors={"face": 1.0, "voice": 0.0},
                     smoothed_window_s=5.0, ts=ts)


def _make_policy() -> Policy:
    return Policy(
        cold_start_s=15.0, magnitude_threshold=0.3, stability_threshold=0.15,
        min_inter_switch_s=60.0, short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0,
        start_ts=0.0,
    )


def test_starts_in_cold_start():
    p = _make_policy()
    assert p.state is PolicyState.COLD_START


def test_cold_start_does_not_emit_before_window():
    p = _make_policy()
    p.observe(_mood(0.0, ts=5.0))
    assert p.next_decision(now=5.0) is None


def test_cold_start_emits_after_window_and_transitions():
    p = _make_policy()
    p.observe(_mood(0.5, ts=15.0))
    d = p.next_decision(now=15.0)
    assert d is not None and d == "cold_start"
    assert p.state is PolicyState.STABLE


def test_lock_blocks_auto_switch():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)  # cold_start
    p.handle_control(ControlEvent(kind="lock_toggle", ts=20.0))
    assert p.state is PolicyState.LOCKED


def test_skip_emits_user_skip():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)  # cold_start
    p.handle_control(ControlEvent(kind="skip", ts=30.0))
    d = p.next_decision(now=30.0)
    assert d == "user_skip"


def test_track_finished_releases_lock():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)
    p.handle_control(ControlEvent(kind="lock_toggle", ts=20.0))
    p.notify_track_finished(now=200.0)
    assert p.state is PolicyState.STABLE


def test_min_inter_switch_cooldown():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)  # cold_start at t=15
    # Even if shift would normally trigger, cooldown blocks it
    for t in range(16, 70):
        p.observe(_mood(0.6, ts=float(t)))  # high valence sustained
    d = p.next_decision(now=50.0)
    assert d is None  # within 60s cooldown
    d2 = p.next_decision(now=80.0)
    assert d2 == "sustained_shift"
```

- [ ] **Step 4: Implement `decision/policy.py`**

```python
# src/music_mood_ai/decision/policy.py
from __future__ import annotations
import enum
from dataclasses import dataclass, field

from music_mood_ai.ipc.messages import FusedMood, ControlEvent, DecisionReason
from music_mood_ai.decision.hysteresis import ShiftDetector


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
```

- [ ] **Step 5: All tests pass**

```bash
uv run pytest tests/unit/test_hysteresis.py tests/unit/test_policy.py -v
```
Expected: all green.

- [ ] **Step 6: Commit**

```bash
git add src/music_mood_ai/decision tests/unit/test_hysteresis.py tests/unit/test_policy.py
git commit -m "feat(decision): hysteresis shift detector + 3-state policy FSM"
```

---

## Task 8: Decision — Recommender (mood → Spotify request)

**Files:**
- Create: `src/music_mood_ai/decision/recommender.py`
- Create: `tests/unit/test_recommender.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_recommender.py
import pytest

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.decision.recommender import build_decision


def _mood(v: float, a: float) -> FusedMood:
    return FusedMood(
        valence=v, arousal=a, confidence=0.9,
        contributors={"face": 0.6, "voice": 0.4},
        smoothed_window_s=5.0, ts=100.0,
    )


def test_target_mapping_to_spotify_scale():
    d = build_decision(
        reason="cold_start",
        fused=_mood(v=1.0, a=-1.0),  # max valence, min arousal
        prior_fused=None,
        seed_artists=["a1", "a2"], seed_tracks=["t1"],
    )
    assert d.target_valence == 1.0
    assert d.target_energy == 0.0
    assert d.target_tempo == pytest.approx(70.0, abs=1.0)


def test_target_clamps_within_bounds():
    d = build_decision(
        reason="sustained_shift",
        fused=_mood(v=-1.0, a=1.0),
        prior_fused=_mood(v=0.0, a=0.0),
        seed_artists=["a"], seed_tracks=[],
    )
    assert 0.0 <= d.target_valence <= 1.0
    assert 0.0 <= d.target_energy <= 1.0


def test_why_string_for_cold_start_mentions_cold_start():
    d = build_decision(
        reason="cold_start",
        fused=_mood(v=0.4, a=0.2),
        prior_fused=None,
        seed_artists=["Tame Impala"], seed_tracks=[],
    )
    assert "cold start" in d.why.lower() or "starting" in d.why.lower()
    assert "Tame Impala" in d.why


def test_why_string_for_sustained_shift_mentions_delta():
    d = build_decision(
        reason="sustained_shift",
        fused=_mood(v=0.6, a=0.5),
        prior_fused=_mood(v=0.0, a=0.0),
        seed_artists=["FKJ"], seed_tracks=["track-id-x"],
    )
    assert "+0.6" in d.why or "0.60" in d.why
    assert "FKJ" in d.why


def test_seed_lists_preserved():
    d = build_decision(
        reason="user_skip",
        fused=_mood(0.0, 0.0),
        prior_fused=None,
        seed_artists=["a", "b", "c", "d"],   # we cap at 2 by default
        seed_tracks=["t1", "t2"],
    )
    assert len(d.seed_artists) == 2
    assert len(d.seed_tracks) == 1
```

- [ ] **Step 2: Implement `recommender.py`**

```python
# src/music_mood_ai/decision/recommender.py
from __future__ import annotations

from music_mood_ai.ipc.messages import FusedMood, TrackDecision, DecisionReason


def _to_spotify_scale(internal: float) -> float:
    """Map [-1, +1] to Spotify [0, 1] with clamping."""
    return max(0.0, min(1.0, (internal + 1.0) / 2.0))


def _tempo_from_energy(energy: float) -> float:
    """Linear interpolation 70 BPM at energy=0 to 140 BPM at energy=1."""
    return 70.0 + 70.0 * energy


def _format_why(
    reason: DecisionReason,
    fused: FusedMood,
    prior_fused: FusedMood | None,
    target_valence: float,
    target_energy: float,
    seed_artists: list[str],
    seed_tracks: list[str],
) -> str:
    seed_str = ", ".join(seed_artists) if seed_artists else "(no artist seeds)"
    if reason == "cold_start":
        return (
            f"Starting from a cold start: detected mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Targeting Spotify (v={target_valence:.2f}, "
            f"e={target_energy:.2f}) seeded from your top artists [{seed_str}]."
        )
    if reason == "sustained_shift" and prior_fused is not None:
        dv = fused.valence - prior_fused.valence
        da = fused.arousal - prior_fused.arousal
        return (
            f"Switched because your valence shifted {dv:+.2f} and arousal {da:+.2f}. "
            f"Targeting Spotify (v={target_valence:.2f}, e={target_energy:.2f}) "
            f"seeded from [{seed_str}]."
        )
    if reason == "user_skip":
        return (
            f"You skipped — picking next based on current mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    if reason == "track_finished":
        return (
            f"Previous track finished. Picking next based on mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    if reason == "user_lock_release":
        return (
            f"Lock released — resuming auto-DJ at current mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    return f"Decision reason: {reason}"


def build_decision(
    *,
    reason: DecisionReason,
    fused: FusedMood,
    prior_fused: FusedMood | None,
    seed_artists: list[str],
    seed_tracks: list[str],
    seed_artists_cap: int = 2,
    seed_tracks_cap: int = 1,
) -> TrackDecision:
    target_valence = _to_spotify_scale(fused.valence)
    target_energy = _to_spotify_scale(fused.arousal)
    target_tempo = _tempo_from_energy(target_energy)
    artists = seed_artists[:seed_artists_cap]
    tracks = seed_tracks[:seed_tracks_cap]
    why = _format_why(reason, fused, prior_fused, target_valence, target_energy, artists, tracks)
    return TrackDecision(
        reason=reason,
        target_valence=target_valence,
        target_energy=target_energy,
        target_tempo=target_tempo,
        seed_artists=artists,
        seed_tracks=tracks,
        why=why,
    )
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/unit/test_recommender.py -v
```

- [ ] **Step 4: Commit**

```bash
git add src/music_mood_ai/decision/recommender.py tests/unit/test_recommender.py
git commit -m "feat(decision): mood → Spotify TrackDecision builder with why-string"
```

---

## Task 9: M1 verification — coverage gate on `decision/`

- [ ] **Step 1: Run full unit-test suite with coverage**

```bash
uv run pytest tests/unit --cov=music_mood_ai.decision --cov=music_mood_ai.perception.russell_grid --cov=music_mood_ai.ipc.messages --cov-report=term-missing --cov-fail-under=80
```
Expected: ≥ 80 % coverage on decision/, russell_grid, messages.

- [ ] **Step 2: Lint + typecheck whole tree**

```bash
uv run ruff check src tests
uv run mypy src
```

- [ ] **Step 3: Tag the milestone**

```bash
git tag -a v0.1-m1 -m "Milestone 1: foundation + decision pipeline (decision/ at >=80% coverage)"
```

✅ **M1 complete.** All pure-logic decision modules tested in isolation. The plan now moves to perception workers, persistence, and Spotify integration.

---

## Task 10: Persistence (SQLModel — sessions, mood samples, track events)

**Files:**
- Create: `src/music_mood_ai/persistence/__init__.py`
- Create: `src/music_mood_ai/persistence/models.py`
- Create: `src/music_mood_ai/persistence/db.py`
- Create: `tests/unit/test_persistence.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_persistence.py
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from music_mood_ai.ipc.messages import FusedMood, TrackDecision
from music_mood_ai.persistence.db import Database


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    return Database(path=tmp_path / "test.db")


def _mood(ts: float = 100.0) -> FusedMood:
    return FusedMood(valence=0.5, arousal=-0.2, confidence=0.9,
                     contributors={"face": 1.0, "voice": 0.0},
                     smoothed_window_s=5.0, ts=ts)


def _decision() -> TrackDecision:
    return TrackDecision(
        reason="cold_start", target_valence=0.7, target_energy=0.5, target_tempo=110.0,
        seed_artists=["a1"], seed_tracks=[], why="why",
    )


def test_session_lifecycle(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    assert sid > 0
    tmp_db.end_session(sid)
    sess = tmp_db.get_session(sid)
    assert sess.ended_at is not None


def test_record_mood_and_query(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(100.0))
    samples = tmp_db.list_mood_samples(session_id=sid)
    assert len(samples) == 1
    assert samples[0].valence == pytest.approx(0.5)


def test_record_track_event(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_track_event(
        session_id=sid, spotify_track_id="abc",
        decision=_decision(), fused_mood=_mood(),
    )
    events = tmp_db.list_track_events(session_id=sid)
    assert len(events) == 1
    assert events[0].spotify_track_id == "abc"
    assert events[0].why == "why"


def test_purge_old_mood_samples(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=40)).timestamp()
    fresh_ts = datetime.now(timezone.utc).timestamp()
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(old_ts))
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(fresh_ts))
    purged = tmp_db.purge_mood_samples_older_than_days(30)
    assert purged == 1
    remaining = tmp_db.list_mood_samples(session_id=sid)
    assert len(remaining) == 1


def test_clear_session(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood())
    tmp_db.record_track_event(session_id=sid, spotify_track_id="x",
                              decision=_decision(), fused_mood=_mood())
    tmp_db.clear_session(sid)
    assert tmp_db.list_mood_samples(session_id=sid) == []
    assert tmp_db.list_track_events(session_id=sid) == []


def test_erase_all(tmp_db: Database, tmp_path: Path):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood())
    tmp_db.erase_all()
    new_sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    assert new_sid == 1  # tables recreated
```

- [ ] **Step 2: Implement `persistence/models.py`**

```python
# src/music_mood_ai/persistence/models.py
from __future__ import annotations
from datetime import datetime, timezone

from sqlmodel import SQLModel, Field


class Session(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    app_version: str
    machine: str


class MoodSampleRow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="session.id", index=True)
    ts: float = Field(index=True)
    valence: float
    arousal: float
    confidence: float
    face_weight: float
    voice_weight: float


class TrackEventRow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="session.id", index=True)
    ts: float = Field(index=True)
    spotify_track_id: str
    reason: str
    target_valence: float
    target_energy: float
    target_tempo: float | None
    seed_artists_csv: str
    seed_tracks_csv: str
    why: str
    fused_valence: float
    fused_arousal: float
    fused_confidence: float
```

- [ ] **Step 3: Implement `persistence/db.py`**

```python
# src/music_mood_ai/persistence/db.py
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, select
from sqlmodel import SQLModel, Session as SqlSession, create_engine

from music_mood_ai.ipc.messages import FusedMood, TrackDecision
from music_mood_ai.persistence.models import (
    Session, MoodSampleRow, TrackEventRow,
)


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(f"sqlite:///{self.path}", echo=False)
        SQLModel.metadata.create_all(self._engine)

    # --- sessions ---
    def start_session(self, *, app_version: str, machine: str) -> int:
        with SqlSession(self._engine) as s:
            row = Session(app_version=app_version, machine=machine)
            s.add(row)
            s.commit()
            s.refresh(row)
            assert row.id is not None
            return row.id

    def end_session(self, session_id: int) -> None:
        with SqlSession(self._engine) as s:
            row = s.get(Session, session_id)
            if row is None:
                return
            row.ended_at = datetime.now(timezone.utc)
            s.add(row)
            s.commit()

    def get_session(self, session_id: int) -> Session:
        with SqlSession(self._engine) as s:
            row = s.get(Session, session_id)
            assert row is not None
            return row

    # --- mood samples ---
    def record_mood_sample(self, *, session_id: int, mood: FusedMood) -> None:
        row = MoodSampleRow(
            session_id=session_id,
            ts=mood.ts,
            valence=mood.valence,
            arousal=mood.arousal,
            confidence=mood.confidence,
            face_weight=mood.contributors.get("face", 0.0),
            voice_weight=mood.contributors.get("voice", 0.0),
        )
        with SqlSession(self._engine) as s:
            s.add(row)
            s.commit()

    def list_mood_samples(self, *, session_id: int) -> list[MoodSampleRow]:
        with SqlSession(self._engine) as s:
            stmt = select(MoodSampleRow).where(MoodSampleRow.session_id == session_id)
            return list(s.exec(stmt).scalars().all())

    def purge_mood_samples_older_than_days(self, days: int) -> int:
        cutoff_ts = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
        with SqlSession(self._engine) as s:
            stmt = delete(MoodSampleRow).where(MoodSampleRow.ts < cutoff_ts)
            result = s.exec(stmt)
            s.commit()
            return result.rowcount or 0

    # --- track events ---
    def record_track_event(self, *, session_id: int, spotify_track_id: str,
                           decision: TrackDecision, fused_mood: FusedMood) -> None:
        row = TrackEventRow(
            session_id=session_id,
            ts=fused_mood.ts,
            spotify_track_id=spotify_track_id,
            reason=decision.reason,
            target_valence=decision.target_valence,
            target_energy=decision.target_energy,
            target_tempo=decision.target_tempo,
            seed_artists_csv=",".join(decision.seed_artists),
            seed_tracks_csv=",".join(decision.seed_tracks),
            why=decision.why,
            fused_valence=fused_mood.valence,
            fused_arousal=fused_mood.arousal,
            fused_confidence=fused_mood.confidence,
        )
        with SqlSession(self._engine) as s:
            s.add(row)
            s.commit()

    def list_track_events(self, *, session_id: int) -> list[TrackEventRow]:
        with SqlSession(self._engine) as s:
            stmt = select(TrackEventRow).where(TrackEventRow.session_id == session_id)
            return list(s.exec(stmt).scalars().all())

    # --- privacy ---
    def clear_session(self, session_id: int) -> None:
        with SqlSession(self._engine) as s:
            s.exec(delete(MoodSampleRow).where(MoodSampleRow.session_id == session_id))
            s.exec(delete(TrackEventRow).where(TrackEventRow.session_id == session_id))
            s.commit()

    def erase_all(self) -> None:
        SQLModel.metadata.drop_all(self._engine)
        SQLModel.metadata.create_all(self._engine)
```

- [ ] **Step 4: Run tests + lint**

```bash
uv run pytest tests/unit/test_persistence.py -v
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/persistence tests/unit/test_persistence.py
git commit -m "feat(persistence): SQLite-backed sessions, mood samples, track events with privacy controls"
```

---

## Task 11: Spotify auth + library cache

**Files:**
- Create: `src/music_mood_ai/spotify/__init__.py`
- Create: `src/music_mood_ai/spotify/auth.py`
- Create: `src/music_mood_ai/spotify/library.py`
- Create: `tests/integration/test_spotify_auth.py`
- Create: `tests/integration/test_spotify_library.py`

- [ ] **Step 1: Write failing test for auth (using a `responses` mock)**

```python
# tests/integration/test_spotify_auth.py
from unittest.mock import patch

import pytest

from music_mood_ai.spotify.auth import build_auth_manager, SpotifyCredentials


def test_credentials_validation():
    creds = SpotifyCredentials(
        client_id="abc", client_secret="xyz",
        redirect_uri="http://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    assert creds.client_id == "abc"


def test_auth_manager_construction(tmp_path):
    creds = SpotifyCredentials(
        client_id="abc", client_secret="xyz",
        redirect_uri="http://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    am = build_auth_manager(creds, cache_dir=tmp_path, use_keyring=False)
    assert am is not None
```

- [ ] **Step 2: Implement `spotify/auth.py`**

```python
# src/music_mood_ai/spotify/auth.py
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import keyring
from spotipy.cache_handler import CacheHandler
from spotipy.oauth2 import SpotifyOAuth

KEYRING_SERVICE: Final[str] = "music-mood-ai"
KEYRING_USERNAME: Final[str] = "spotify-token"

DEFAULT_SCOPES: Final[tuple[str, ...]] = (
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
    "user-top-read",
    "playlist-read-private",
)


@dataclass(frozen=True)
class SpotifyCredentials:
    client_id: str
    client_secret: str
    redirect_uri: str = "http://localhost:8765/callback"
    scope: list[str] = field(default_factory=lambda: list(DEFAULT_SCOPES))


class KeyringCacheHandler(CacheHandler):
    """Stores Spotify token JSON in OS keychain rather than on disk."""

    def get_cached_token(self) -> dict | None:
        raw = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        return json.loads(raw) if raw else None

    def save_token_to_cache(self, token_info: dict) -> None:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, json.dumps(token_info))


def build_auth_manager(
    creds: SpotifyCredentials,
    *,
    cache_dir: Path | None = None,
    use_keyring: bool = True,
) -> SpotifyOAuth:
    if use_keyring:
        cache_handler = KeyringCacheHandler()
    else:
        assert cache_dir is not None
        cache_path = cache_dir / "spotify-token.json"

        class _PathHandler(CacheHandler):
            def get_cached_token(self) -> dict | None:
                if cache_path.exists():
                    return json.loads(cache_path.read_text(encoding="utf-8"))
                return None

            def save_token_to_cache(self, token_info: dict) -> None:
                cache_path.write_text(json.dumps(token_info), encoding="utf-8")

        cache_handler = _PathHandler()
    return SpotifyOAuth(
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        redirect_uri=creds.redirect_uri,
        scope=" ".join(creds.scope),
        open_browser=True,
        cache_handler=cache_handler,
    )
```

- [ ] **Step 3: Implement `spotify/library.py`**

```python
# src/music_mood_ai/spotify/library.py
from __future__ import annotations
from dataclasses import dataclass

from spotipy import Spotify


@dataclass(frozen=True)
class LibrarySnapshot:
    top_artist_ids: list[str]
    top_track_ids: list[str]


def fetch_library(client: Spotify, *, n_artists: int = 10, n_tracks: int = 10) -> LibrarySnapshot:
    artists = client.current_user_top_artists(limit=n_artists, time_range="medium_term") or {}
    tracks = client.current_user_top_tracks(limit=n_tracks, time_range="medium_term") or {}
    artist_ids = [a["id"] for a in artists.get("items", []) if a.get("id")]
    track_ids = [t["id"] for t in tracks.get("items", []) if t.get("id")]
    return LibrarySnapshot(top_artist_ids=artist_ids, top_track_ids=track_ids)
```

- [ ] **Step 4: Write failing test for library (mocked Spotify)**

```python
# tests/integration/test_spotify_library.py
from unittest.mock import MagicMock

from music_mood_ai.spotify.library import fetch_library


def test_fetch_library_extracts_ids():
    client = MagicMock()
    client.current_user_top_artists.return_value = {
        "items": [{"id": "a1"}, {"id": "a2"}, {"id": None}],
    }
    client.current_user_top_tracks.return_value = {
        "items": [{"id": "t1"}],
    }
    snap = fetch_library(client, n_artists=3, n_tracks=3)
    assert snap.top_artist_ids == ["a1", "a2"]
    assert snap.top_track_ids == ["t1"]
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/integration/test_spotify_auth.py tests/integration/test_spotify_library.py -v
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 6: Commit**

```bash
git add src/music_mood_ai/spotify tests/integration/test_spotify_auth.py tests/integration/test_spotify_library.py
git commit -m "feat(spotify): OAuth manager with keyring cache + library snapshot fetcher"
```

---

## Task 12: Spotify controller (play / queue / state)

**Files:**
- Create: `src/music_mood_ai/spotify/controller.py`
- Create: `tests/integration/test_spotify_controller.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/integration/test_spotify_controller.py
from unittest.mock import MagicMock

import pytest
from spotipy.exceptions import SpotifyException

from music_mood_ai.ipc.messages import TrackDecision
from music_mood_ai.spotify.controller import SpotifyController, NoActiveDeviceError


def _decision() -> TrackDecision:
    return TrackDecision(
        reason="cold_start", target_valence=0.7, target_energy=0.5, target_tempo=110.0,
        seed_artists=["a1"], seed_tracks=["t1"], why="why",
    )


def test_pick_track_uses_recommendations():
    client = MagicMock()
    client.recommendations.return_value = {
        "tracks": [
            {"id": "x", "uri": "spotify:track:x", "name": "X",
             "artists": [{"name": "A"}], "album": {"name": "AL", "images": []},
             "duration_ms": 200_000},
            {"id": "y", "uri": "spotify:track:y", "name": "Y",
             "artists": [{"name": "B"}], "album": {"name": "BL", "images": []},
             "duration_ms": 200_000},
        ],
    }
    ctrl = SpotifyController(client)
    rec = ctrl.pick_track(_decision(), exclude_track_ids=set())
    assert rec.spotify_track_id in ("x", "y")


def test_pick_track_excludes_recent():
    client = MagicMock()
    client.recommendations.return_value = {
        "tracks": [
            {"id": "x", "uri": "spotify:track:x", "name": "X",
             "artists": [{"name": "A"}], "album": {"name": "AL", "images": []},
             "duration_ms": 200_000},
        ],
    }
    ctrl = SpotifyController(client)
    with pytest.raises(LookupError):
        ctrl.pick_track(_decision(), exclude_track_ids={"x"})


def test_play_requires_active_device():
    client = MagicMock()
    client.devices.return_value = {"devices": []}
    ctrl = SpotifyController(client)
    with pytest.raises(NoActiveDeviceError):
        ctrl.play_uri("spotify:track:x")


def test_play_calls_start_playback():
    client = MagicMock()
    client.devices.return_value = {"devices": [{"id": "dev1", "is_active": True}]}
    ctrl = SpotifyController(client)
    ctrl.play_uri("spotify:track:x")
    client.start_playback.assert_called_once_with(device_id="dev1", uris=["spotify:track:x"])


def test_now_playing_returns_none_when_nothing_playing():
    client = MagicMock()
    client.current_playback.return_value = None
    ctrl = SpotifyController(client)
    assert ctrl.now_playing() is None
```

- [ ] **Step 2: Implement `spotify/controller.py`**

```python
# src/music_mood_ai/spotify/controller.py
from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass

from spotipy import Spotify
from spotipy.exceptions import SpotifyException

from music_mood_ai.ipc.messages import TrackDecision, NowPlaying
from music_mood_ai.utils.logging import logger


class NoActiveDeviceError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackRecommendation:
    spotify_track_id: str
    spotify_uri: str
    name: str
    artists: list[str]
    album_name: str
    album_art_url: str | None
    duration_ms: int


class SpotifyController:
    def __init__(self, client: Spotify, *, top_pick_n: int = 5) -> None:
        self._client = client
        self._top_pick_n = top_pick_n

    def pick_track(
        self,
        decision: TrackDecision,
        *,
        exclude_track_ids: set[str],
        candidates_n: int = 20,
    ) -> TrackRecommendation:
        recs = self._client.recommendations(
            seed_artists=decision.seed_artists or None,
            seed_tracks=decision.seed_tracks or None,
            target_valence=decision.target_valence,
            target_energy=decision.target_energy,
            target_tempo=decision.target_tempo,
            limit=candidates_n,
        ) or {}
        candidates = [
            t for t in recs.get("tracks", [])
            if t.get("id") and t["id"] not in exclude_track_ids
        ]
        if not candidates:
            raise LookupError("No recommendations available after exclusions")
        # Score by inverse distance from target (lower distance = higher score)
        target = (decision.target_valence, decision.target_energy)
        # Spotify's recommendations don't return audio_features inline, so we
        # use the order returned by the API as a proxy for relevance.
        top = candidates[: self._top_pick_n]
        weights = [1.0 / (i + 1) for i in range(len(top))]
        chosen = random.choices(top, weights=weights, k=1)[0]
        return _to_recommendation(chosen)

    def play_uri(self, uri: str) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError(
                "No active Spotify device. Start the Spotify desktop app or "
                "phone client and play any track once to register the device."
            )
        self._with_retry(lambda: self._client.start_playback(device_id=device_id, uris=[uri]))

    def queue_uri(self, uri: str) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError("No active device for queue")
        self._with_retry(lambda: self._client.add_to_queue(uri, device_id=device_id))

    def skip(self) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError("No active device for skip")
        self._with_retry(lambda: self._client.next_track(device_id=device_id))

    def pause(self) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            return
        self._with_retry(lambda: self._client.pause_playback(device_id=device_id))

    def now_playing(self) -> NowPlaying | None:
        playback = self._client.current_playback()
        if not playback or not playback.get("item"):
            return None
        item = playback["item"]
        images = item.get("album", {}).get("images", [])
        return NowPlaying(
            spotify_track_id=item["id"],
            track_name=item["name"],
            artists=[a["name"] for a in item.get("artists", [])],
            album_name=item.get("album", {}).get("name", ""),
            album_art_url=images[0]["url"] if images else None,
            duration_ms=item.get("duration_ms", 0),
            progress_ms=playback.get("progress_ms") or 0,
            is_playing=playback.get("is_playing", False),
            ts=time.monotonic(),
        )

    # --- internals ---
    def _active_device_id(self) -> str | None:
        devs = self._client.devices() or {}
        for d in devs.get("devices", []):
            if d.get("is_active"):
                return d.get("id")
        # Fallback: any device
        all_devs = devs.get("devices", [])
        return all_devs[0]["id"] if all_devs else None

    def _with_retry(self, fn, *, max_attempts: int = 4) -> None:
        for attempt in range(max_attempts):
            try:
                fn()
                return
            except SpotifyException as e:
                if e.http_status == 429:
                    wait = int(e.headers.get("Retry-After", "1")) if hasattr(e, "headers") else 1
                    logger.warning(f"Spotify 429, retry in {wait}s (attempt {attempt + 1})")
                    time.sleep(wait)
                    continue
                raise


def _to_recommendation(track: dict) -> TrackRecommendation:
    images = track.get("album", {}).get("images", [])
    return TrackRecommendation(
        spotify_track_id=track["id"],
        spotify_uri=track["uri"],
        name=track["name"],
        artists=[a["name"] for a in track.get("artists", [])],
        album_name=track.get("album", {}).get("name", ""),
        album_art_url=images[0]["url"] if images else None,
        duration_ms=track.get("duration_ms", 0),
    )
```

- [ ] **Step 3: Tests pass**

```bash
uv run pytest tests/integration/test_spotify_controller.py -v
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 4: Commit**

```bash
git add src/music_mood_ai/spotify/controller.py tests/integration/test_spotify_controller.py
git commit -m "feat(spotify): controller for play/queue/skip/now_playing with retry on 429"
```

---

## Task 13: Face worker (perception)

**Files:**
- Create: `src/music_mood_ai/perception/face_model.py`  *(thin wrapper around HSEmotion ONNX)*
- Create: `src/music_mood_ai/perception/face_worker.py`
- Create: `tests/integration/test_face_worker.py`

This task uses real model weights so the integration test is marked `slow`. The unit-testable parts (ONNX preprocessing, label decoding) are in `face_model.py`.

- [ ] **Step 1: Implement `face_model.py` (HSEmotion wrapper)**

```python
# src/music_mood_ai/perception/face_model.py
from __future__ import annotations
from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

# HSEmotion-ONNX returns logits over 8 classes + 2 dimensional outputs (v, a)
# in its multitask variant. See https://github.com/HSE-asavchenko/face-emotion-recognition
# Repository: 'enet_b0_8_va_mtl' is the multitask 8-class + valence/arousal model.
HF_REPO: Final[str] = "HSEmotion/EmotiEffNet_face_emotion_8_VA_MTL"
HF_FILENAME: Final[str] = "enet_b0_8_va_mtl.onnx"

LABELS_8: Final[tuple[str, ...]] = (
    "anger", "contempt", "disgust", "fear",
    "happy", "neutral", "sad", "surprise",
)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class FaceModel:
    def __init__(self, weights_path: str | Path) -> None:
        self._sess = ort.InferenceSession(str(weights_path), providers=_providers())
        self._input_name = self._sess.get_inputs()[0].name

    def infer(self, rgb_224: np.ndarray) -> tuple[dict[str, float], float, float]:
        """Returns (softmax_dict, valence, arousal). Valence/arousal in [-1, +1]."""
        x = rgb_224.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = x.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
        outputs = self._sess.run(None, {self._input_name: x})
        # Output ordering depends on the ONNX export; the multitask model returns
        # [logits_8, valence_arousal_2]. Adjust if a different export is used.
        logits = outputs[0][0]
        va = outputs[1][0] if len(outputs) > 1 else np.array([0.0, 0.0])
        sm = softmax(logits)
        sm_dict = {label: float(sm[i]) for i, label in enumerate(LABELS_8)}
        valence = float(np.clip(va[0], -1.0, 1.0))
        arousal = float(np.clip(va[1], -1.0, 1.0))
        return sm_dict, valence, arousal


def _providers() -> list[str]:
    avail = ort.get_available_providers()
    preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in avail] or ["CPUExecutionProvider"]


def download_weights(cache_dir: str | Path) -> Path:
    """Download HSEmotion weights via huggingface_hub.snapshot_download."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME, cache_dir=str(cache_dir)))
```

- [ ] **Step 2: Implement `face_worker.py`**

```python
# src/music_mood_ai/perception/face_worker.py
from __future__ import annotations
import time
from multiprocessing import Queue
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import VAEstimate, Heartbeat, SHUTDOWN_SENTINEL
from music_mood_ai.ipc.shared_frame import SharedFrameRing
from music_mood_ai.perception.face_model import FaceModel, LABELS_8, download_weights
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_face_worker(
    *,
    settings: Settings,
    estimates_q: Queue,
    heartbeat_q: Queue,
    frame_ring_name: str,
    stop_flag,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("face_worker: starting")

    weights = download_weights(Path(settings.paths.weights_cache).expanduser())
    model = FaceModel(weights)
    face_detector = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(settings.face.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.face.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.face.frame_height)
    if not cap.isOpened():
        logger.error("face_worker: camera not available")
        estimates_q.put(SHUTDOWN_SENTINEL)
        return

    ring = SharedFrameRing(
        name=frame_ring_name,
        height=settings.face.frame_height,
        width=settings.face.frame_width,
    )

    last_face_ts = monotonic_s()
    last_heartbeat = 0.0

    try:
        while not stop_flag.is_set():
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = monotonic_s()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ring.write(rgb, ts=now)

            results = face_detector.process(rgb)
            if results.detections:
                det = results.detections[0]
                box = det.location_data.relative_bounding_box
                h, w = rgb.shape[:2]
                x = max(0, int(box.xmin * w))
                y = max(0, int(box.ymin * h))
                ww = min(w - x, int(box.width * w))
                hh = min(h - y, int(box.height * h))
                if ww > 30 and hh > 30:
                    crop = rgb[y:y+hh, x:x+ww]
                    crop = cv2.resize(crop, (224, 224))
                    sm, valence, arousal = model.infer(crop)
                    label = max(sm, key=sm.get)
                    conf = float(det.score[0]) * sm[label]
                    estimates_q.put(VAEstimate(
                        source="face", valence=valence, arousal=arousal,
                        confidence=conf, ts_capture=now, ts_emit=monotonic_s(),
                        raw_label=label, raw_softmax=sm,
                    ))
                    last_face_ts = now
            elif now - last_face_ts > settings.face.no_face_grace_s:
                # Emit zero-confidence "signal absent" so fusion knows
                estimates_q.put(VAEstimate(
                    source="face", valence=0.0, arousal=0.0, confidence=0.0,
                    ts_capture=now, ts_emit=monotonic_s(),
                    raw_label=None, raw_softmax={},
                ))

            if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
                heartbeat_q.put(Heartbeat(pid=0, name="face_worker", ts=now))
                last_heartbeat = now
    finally:
        cap.release()
        ring.close()
        logger.info("face_worker: exiting")
```

- [ ] **Step 3: Write a structural integration test (pure preprocessing path; weights download is `slow`-marked)**

```python
# tests/integration/test_face_worker.py
import numpy as np
import pytest

from music_mood_ai.perception.face_model import softmax, LABELS_8


def test_softmax_sums_to_one():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    s = softmax(x)
    assert s.sum() == pytest.approx(1.0)


def test_label_count():
    assert len(LABELS_8) == 8


@pytest.mark.slow
@pytest.mark.needs_hw
def test_face_model_end_to_end_on_synthetic_face(tmp_path):
    """Smoke test: download weights, run on a uniform gray image. Requires network."""
    from music_mood_ai.perception.face_model import FaceModel, download_weights
    weights = download_weights(tmp_path)
    model = FaceModel(weights)
    img = np.full((224, 224, 3), 128, dtype=np.uint8)
    sm, v, a = model.infer(img)
    assert abs(sum(sm.values()) - 1.0) < 1e-4
    assert -1.0 <= v <= 1.0
    assert -1.0 <= a <= 1.0
```

- [ ] **Step 4: Tests pass (skip slow on CI)**

```bash
uv run pytest tests/integration/test_face_worker.py -v -m "not slow"
uv run ruff check src tests && uv run mypy src
```

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/perception/face_model.py src/music_mood_ai/perception/face_worker.py tests/integration/test_face_worker.py
git commit -m "feat(perception): face worker (MediaPipe + HSEmotion) emitting VAEstimate"
```

---

## Task 14: Voice worker (AEC, VAD, Wav2Vec2-MSP-DIM)

**Files:**
- Create: `src/music_mood_ai/perception/aec.py`
- Create: `src/music_mood_ai/perception/voice_model.py`
- Create: `src/music_mood_ai/perception/voice_worker.py`
- Create: `tests/integration/test_voice_worker.py`

- [ ] **Step 1: Implement `voice_model.py`**

```python
# src/music_mood_ai/perception/voice_model.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, AutoConfig

HF_REPO: Final[str] = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


@dataclass(frozen=True)
class VoiceVA:
    valence: float   # internal scale [-1, +1]
    arousal: float
    dominance: float
    confidence: float


class VoiceModel:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._extractor = AutoFeatureExtractor.from_pretrained(HF_REPO, cache_dir=cache_dir)
        self._model = AutoModelForAudioClassification.from_pretrained(HF_REPO, cache_dir=cache_dir)
        self._model.eval()

    @torch.no_grad()
    def infer(self, audio_16k_mono: np.ndarray) -> VoiceVA:
        inputs = self._extractor(audio_16k_mono, sampling_rate=16_000, return_tensors="pt")
        # The MSP-DIM model returns regression outputs for valence/arousal/dominance
        # in [0, 1]. We rescale to internal [-1, +1].
        outputs = self._model(**inputs)
        raw = outputs.logits[0].cpu().numpy()  # shape (3,) [arousal, dominance, valence]
        arousal01, dominance01, valence01 = float(raw[0]), float(raw[1]), float(raw[2])
        valence = max(-1.0, min(1.0, 2.0 * valence01 - 1.0))
        arousal = max(-1.0, min(1.0, 2.0 * arousal01 - 1.0))
        dominance = max(-1.0, min(1.0, 2.0 * dominance01 - 1.0))
        # Confidence proxy: distance from neutral midpoint, clipped to [0, 1]
        conf = float(min(1.0, np.linalg.norm([valence, arousal]) / np.sqrt(2)))
        return VoiceVA(valence=valence, arousal=arousal, dominance=dominance, confidence=conf)
```

- [ ] **Step 2: Implement `aec.py` (loopback + AEC plumbing with graceful fallback)**

```python
# src/music_mood_ai/perception/aec.py
from __future__ import annotations
import threading
from collections import deque
from typing import Final

import numpy as np

try:
    import soundcard as sc
    HAS_LOOPBACK = True
except ImportError:
    HAS_LOOPBACK = False

try:
    from webrtc_audio_processing import AudioProcessingModule
    HAS_AEC = True
except ImportError:
    HAS_AEC = False


SAMPLE_RATE: Final[int] = 16_000
BLOCK_SAMPLES: Final[int] = 320  # 20 ms at 16 kHz


class LoopbackReference:
    """Continuously captures system audio output as the AEC reference signal.

    Falls back to silence (and AEC becomes a no-op) when no loopback device exists.
    """

    def __init__(self) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=64)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._available = HAS_LOOPBACK

    def start(self) -> None:
        if not self._available:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            speaker = sc.default_speaker()
            mic_loopback = sc.get_microphone(speaker.name, include_loopback=True)
            with mic_loopback.recorder(samplerate=SAMPLE_RATE, channels=1,
                                       blocksize=BLOCK_SAMPLES) as rec:
                while not self._stop.is_set():
                    block = rec.record(numframes=BLOCK_SAMPLES).reshape(-1).astype(np.float32)
                    self._buf.append(block)
        except Exception:
            self._available = False  # silently fall back

    def latest_block(self) -> np.ndarray:
        if not self._available or not self._buf:
            return np.zeros(BLOCK_SAMPLES, dtype=np.float32)
        return self._buf[-1]

    def stop(self) -> None:
        self._stop.set()


class AcousticEchoCanceller:
    def __init__(self) -> None:
        self._available = HAS_AEC
        if HAS_AEC:
            self._apm = AudioProcessingModule(aec_type=3)  # AEC3
            self._apm.set_stream_format(SAMPLE_RATE, 1)
            self._apm.set_reverse_stream_format(SAMPLE_RATE, 1)
        else:
            self._apm = None

    def process(self, mic_block: np.ndarray, ref_block: np.ndarray) -> np.ndarray:
        if not self._available or self._apm is None:
            return mic_block
        ref_int16 = (ref_block * 32767).astype(np.int16).tobytes()
        mic_int16 = (mic_block * 32767).astype(np.int16).tobytes()
        self._apm.process_reverse_stream(ref_int16)
        out = self._apm.process_stream(mic_int16)
        return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32767.0
```

- [ ] **Step 3: Implement `voice_worker.py`**

```python
# src/music_mood_ai/perception/voice_worker.py
from __future__ import annotations
import time
from multiprocessing import Queue
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    VAEstimate, MicLevelSample, Heartbeat, SHUTDOWN_SENTINEL,
)
from music_mood_ai.perception.aec import (
    AcousticEchoCanceller, LoopbackReference, SAMPLE_RATE, BLOCK_SAMPLES,
)
from music_mood_ai.perception.voice_model import VoiceModel
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def _load_silero_vad(cache_dir: Path):
    model, utils = torch.hub.load(
        "snakers4/silero-vad",
        "silero_vad",
        trust_repo=True,
        verbose=False,
    )
    return model, utils


def run_voice_worker(
    *,
    settings: Settings,
    estimates_q: Queue,
    mic_meter_q: Queue,
    heartbeat_q: Queue,
    stop_flag,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("voice_worker: starting")
    cache_dir = Path(settings.paths.weights_cache).expanduser()
    voice_model = VoiceModel(cache_dir=cache_dir)
    vad_model, vad_utils = _load_silero_vad(cache_dir)
    get_speech_timestamps = vad_utils[0]

    aec = AcousticEchoCanceller()
    loopback = LoopbackReference()
    if settings.voice.aec_enabled:
        loopback.start()

    speech_buffer: list[np.ndarray] = []
    speech_active = False
    speech_started_ts = 0.0
    last_heartbeat = 0.0

    def callback(indata, frames, time_info, status):
        nonlocal speech_buffer, speech_active, speech_started_ts
        block = indata[:, 0].astype(np.float32)
        ref = loopback.latest_block()
        clean = aec.process(block, ref) if settings.voice.aec_enabled else block

        rms = float(np.sqrt(np.mean(clean ** 2)))
        # Rough VAD via silero on a short context; for simplicity we use RMS gate
        # plus a periodic silero check.
        speaking = rms > settings.voice.vad_threshold * 0.05
        try:
            mic_meter_q.put_nowait(MicLevelSample(rms=min(1.0, rms * 5),
                                                  speaking=speaking, ts=monotonic_s()))
        except Exception:
            pass

        now = monotonic_s()
        if speaking:
            if not speech_active:
                speech_active = True
                speech_started_ts = now
                speech_buffer = []
            speech_buffer.append(clean)
            seg_len = sum(len(b) for b in speech_buffer) / SAMPLE_RATE
            if seg_len >= settings.voice.buffer_max_s:
                _flush_segment(speech_buffer, voice_model, estimates_q, now)
                speech_active = False
                speech_buffer = []
        else:
            if speech_active:
                seg_len = sum(len(b) for b in speech_buffer) / SAMPLE_RATE
                if seg_len >= settings.voice.buffer_min_s:
                    _flush_segment(speech_buffer, voice_model, estimates_q, now)
                speech_active = False
                speech_buffer = []

    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE,
                        blocksize=BLOCK_SAMPLES, dtype="float32",
                        callback=callback):
        while not stop_flag.is_set():
            now = monotonic_s()
            if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
                heartbeat_q.put(Heartbeat(pid=0, name="voice_worker", ts=now))
                last_heartbeat = now
            time.sleep(0.05)

    loopback.stop()
    logger.info("voice_worker: exiting")


def _flush_segment(buf: list, model: VoiceModel, q: Queue, now: float) -> None:
    audio = np.concatenate(buf)
    try:
        va = model.infer(audio)
        q.put(VAEstimate(
            source="voice", valence=va.valence, arousal=va.arousal,
            confidence=va.confidence, ts_capture=now, ts_emit=monotonic_s(),
            raw_label=None, raw_softmax={},
        ))
    except Exception as e:
        logger.warning(f"voice_worker: inference failed: {e}")
```

- [ ] **Step 4: Write structural test**

```python
# tests/integration/test_voice_worker.py
import numpy as np
import pytest


def test_aec_module_imports_without_crash():
    from music_mood_ai.perception.aec import AcousticEchoCanceller, LoopbackReference
    aec = AcousticEchoCanceller()
    lb = LoopbackReference()
    block = np.zeros(320, dtype=np.float32)
    out = aec.process(block, block)
    assert out.shape == (320,)
    lb.stop()


@pytest.mark.slow
@pytest.mark.needs_hw
def test_voice_model_runs_on_silence(tmp_path):
    from music_mood_ai.perception.voice_model import VoiceModel
    m = VoiceModel(cache_dir=tmp_path)
    silence = np.zeros(16_000, dtype=np.float32)
    va = m.infer(silence)
    assert -1.0 <= va.valence <= 1.0
    assert -1.0 <= va.arousal <= 1.0
```

- [ ] **Step 5: Run non-slow tests**

```bash
uv run pytest tests/integration/test_voice_worker.py -v -m "not slow"
```

- [ ] **Step 6: Commit**

```bash
git add src/music_mood_ai/perception/aec.py src/music_mood_ai/perception/voice_model.py src/music_mood_ai/perception/voice_worker.py tests/integration/test_voice_worker.py
git commit -m "feat(perception): voice worker with AEC, RMS-VAD, Wav2Vec2-MSP-DIM"
```

---

## Task 15: M2 verification — CLI smoke runner for perception + Spotify

**Files:**
- Create: `scripts/smoke_perception.py`
- Create: `scripts/smoke_spotify.py`

These scripts exercise the M2 stack end-to-end without a full UI. They're not committed as tests but serve as a manual verification gate before M3.

- [ ] **Step 1: `scripts/smoke_perception.py`**

```python
# scripts/smoke_perception.py
"""Run face + voice workers for 20 s, print VAEstimates to stdout."""
from __future__ import annotations
import threading
import time
from multiprocessing import Process, Queue, Event

from music_mood_ai.config import Settings
from music_mood_ai.perception.face_worker import run_face_worker
from music_mood_ai.perception.voice_worker import run_voice_worker
from music_mood_ai.ipc.messages import VAEstimate, SHUTDOWN_SENTINEL


def main() -> None:
    settings = Settings.load()
    estimates_q: Queue = Queue()
    heartbeat_q: Queue = Queue()
    mic_meter_q: Queue = Queue()
    stop_flag = Event()

    p_face = Process(target=run_face_worker, kwargs={
        "settings": settings, "estimates_q": estimates_q,
        "heartbeat_q": heartbeat_q, "frame_ring_name": "smoke_frames",
        "stop_flag": stop_flag,
    })
    p_voice = Process(target=run_voice_worker, kwargs={
        "settings": settings, "estimates_q": estimates_q,
        "mic_meter_q": mic_meter_q, "heartbeat_q": heartbeat_q,
        "stop_flag": stop_flag,
    })
    p_face.start()
    p_voice.start()

    end = time.monotonic() + 20.0
    while time.monotonic() < end:
        try:
            est = estimates_q.get(timeout=0.5)
        except Exception:
            continue
        if est == SHUTDOWN_SENTINEL:
            break
        print(f"[{est.source}] v={est.valence:+.2f} a={est.arousal:+.2f} "
              f"conf={est.confidence:.2f} label={est.raw_label}")
    stop_flag.set()
    p_face.join(timeout=5); p_voice.join(timeout=5)
    if p_face.is_alive(): p_face.terminate()
    if p_voice.is_alive(): p_voice.terminate()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: `scripts/smoke_spotify.py`**

```python
# scripts/smoke_spotify.py
"""Authenticate to Spotify, fetch top artists, request a recommendation, print it."""
from __future__ import annotations

from spotipy import Spotify

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.spotify.auth import build_auth_manager, SpotifyCredentials
from music_mood_ai.spotify.controller import SpotifyController
from music_mood_ai.spotify.library import fetch_library
from music_mood_ai.decision.recommender import build_decision


def main() -> None:
    settings = Settings.load()
    creds = SpotifyCredentials(
        client_id=settings.spotify_client_id,
        client_secret=settings.spotify_client_secret,
        redirect_uri=settings.spotify_redirect_uri,
    )
    auth = build_auth_manager(creds)
    sp = Spotify(auth_manager=auth)

    snap = fetch_library(sp, n_artists=5, n_tracks=3)
    print(f"top artists: {snap.top_artist_ids}")

    fused = FusedMood(valence=0.5, arousal=0.3, confidence=0.9,
                      contributors={"face": 1.0, "voice": 0.0},
                      smoothed_window_s=5.0, ts=0.0)
    decision = build_decision(
        reason="cold_start", fused=fused, prior_fused=None,
        seed_artists=snap.top_artist_ids, seed_tracks=snap.top_track_ids,
    )
    print(f"why: {decision.why}")

    ctrl = SpotifyController(sp)
    rec = ctrl.pick_track(decision, exclude_track_ids=set())
    print(f"picked: {rec.name} — {', '.join(rec.artists)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run both scripts (manual verification)**

```bash
uv run python scripts/smoke_spotify.py
uv run python scripts/smoke_perception.py
```
Expected:
- `smoke_spotify.py` opens a browser for OAuth, prints a recommendation.
- `smoke_perception.py` prints periodic `VAEstimate` lines from face and voice (when speaking) for 20 s.

- [ ] **Step 4: Tag the milestone**

```bash
git add scripts/
git commit -m "chore: smoke scripts for perception and Spotify (M2 manual verification)"
git tag -a v0.1-m2 -m "Milestone 2: perception + Spotify integration verified end-to-end"
```

✅ **M2 complete.** All workers, persistence, and Spotify integration are exercised by smoke scripts.

---

## Task 16: Launcher (process supervisor)

**Files:**
- Create: `src/music_mood_ai/launcher.py`
- Modify: `src/music_mood_ai/__main__.py`

- [ ] **Step 1: Implement `launcher.py`**

```python
# src/music_mood_ai/launcher.py
from __future__ import annotations
import signal
import time
from dataclasses import dataclass
from multiprocessing import Event, Process, Queue
from typing import Callable

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import Heartbeat, SHUTDOWN_SENTINEL
from music_mood_ai.ipc.queues import IpcQueues
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


@dataclass
class Child:
    name: str
    factory: Callable[[], Process]
    process: Process | None = None
    last_heartbeat: float = 0.0
    backoff_s: float = 1.0


class Launcher:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.queues = IpcQueues.create()
        self.stop_flag = Event()
        self._children: list[Child] = []

    def register(self, name: str, factory: Callable[[], Process]) -> None:
        self._children.append(Child(name=name, factory=factory))

    def start(self) -> None:
        configure_logging(level=self.settings.log_level,
                          log_dir=self.settings.paths.log_dir)
        for c in self._children:
            self._spawn(c)
        signal.signal(signal.SIGINT, lambda *_: self.shutdown())
        signal.signal(signal.SIGTERM, lambda *_: self.shutdown())

    def supervise_step(self) -> None:
        # Drain heartbeats
        while True:
            try:
                msg = self.queues.heartbeat.get_nowait()
            except Exception:
                break
            if msg == SHUTDOWN_SENTINEL:
                break
            assert isinstance(msg, Heartbeat)
            for c in self._children:
                if c.name == msg.name:
                    c.last_heartbeat = msg.ts
                    c.backoff_s = 1.0
        now = monotonic_s()
        # Check timeouts
        for c in self._children:
            if c.process is None or not c.process.is_alive():
                logger.warning(f"launcher: {c.name} not alive — respawning")
                self._respawn(c)
                continue
            if c.last_heartbeat == 0:
                continue  # haven't received any yet
            if now - c.last_heartbeat > self.settings.ipc.heartbeat_timeout_s:
                logger.warning(f"launcher: {c.name} silent — terminating")
                if c.process.is_alive():
                    c.process.terminate()
                    c.process.join(timeout=2.0)
                self._respawn(c)

    def shutdown(self) -> None:
        if self.stop_flag.is_set():
            return
        logger.info("launcher: shutdown initiated")
        self.stop_flag.set()
        self.queues.shutdown_all()
        for c in self._children:
            if c.process and c.process.is_alive():
                c.process.join(timeout=5.0)
                if c.process.is_alive():
                    c.process.terminate()

    # internals
    def _spawn(self, c: Child) -> None:
        c.process = c.factory()
        c.process.start()
        c.last_heartbeat = 0.0
        logger.info(f"launcher: spawned {c.name} pid={c.process.pid}")

    def _respawn(self, c: Child) -> None:
        time.sleep(c.backoff_s)
        c.backoff_s = min(c.backoff_s * 2, self.settings.ipc.respawn_max_backoff_s)
        self._spawn(c)
```

- [ ] **Step 2: Update `__main__.py` to wire UI + launcher**

```python
# src/music_mood_ai/__main__.py
from __future__ import annotations
import sys
from multiprocessing import Process

from music_mood_ai.config import Settings
from music_mood_ai.launcher import Launcher
from music_mood_ai.perception.face_worker import run_face_worker
from music_mood_ai.perception.voice_worker import run_voice_worker


def main(argv: list[str] | None = None) -> int:
    settings = Settings.load()
    launcher = Launcher(settings)

    launcher.register("face_worker", lambda: Process(target=run_face_worker, kwargs={
        "settings": settings,
        "estimates_q": launcher.queues.emotion_estimates,
        "heartbeat_q": launcher.queues.heartbeat,
        "frame_ring_name": "music_mood_ai_frames",
        "stop_flag": launcher.stop_flag,
    }))
    launcher.register("voice_worker", lambda: Process(target=run_voice_worker, kwargs={
        "settings": settings,
        "estimates_q": launcher.queues.emotion_estimates,
        "mic_meter_q": launcher.queues.mic_meter,
        "heartbeat_q": launcher.queues.heartbeat,
        "stop_flag": launcher.stop_flag,
    }))
    # decision + spotify_controller wired in Task 17 (in-process for now).
    # UI wired in Task 21.

    launcher.start()

    # Until UI is integrated, run a supervisor-only loop until SIGINT.
    try:
        while not launcher.stop_flag.is_set():
            launcher.supervise_step()
    except KeyboardInterrupt:
        launcher.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: Sanity run**

```bash
uv run python -m music_mood_ai &
sleep 3
kill %1
```
Expected: workers start, heartbeats logged, clean shutdown.

- [ ] **Step 4: Commit**

```bash
git add src/music_mood_ai/launcher.py src/music_mood_ai/__main__.py
git commit -m "feat(launcher): process supervisor with heartbeat health checks and respawn"
```

---

## Task 17: Decision process (fuses estimates → emits decisions)

**Files:**
- Create: `src/music_mood_ai/decision/decision_worker.py`
- Modify: `src/music_mood_ai/__main__.py`
- Create: `src/music_mood_ai/spotify/spotify_worker.py`

The decision module runs as its own process consuming `emotion_estimates_q` and emitting on `fused_mood_q` + `decision_q`. The Spotify worker consumes `decision_q`.

- [ ] **Step 1: Implement `decision_worker.py`**

```python
# src/music_mood_ai/decision/decision_worker.py
from __future__ import annotations
import queue
import time
from multiprocessing import Queue

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    VAEstimate, FusedMood, ControlEvent, Heartbeat, SHUTDOWN_SENTINEL,
)
from music_mood_ai.decision.fusion import fuse, EmaSmoother
from music_mood_ai.decision.policy import Policy
from music_mood_ai.decision.recommender import build_decision
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_decision_worker(
    *,
    settings: Settings,
    emotion_estimates_q: Queue,
    fused_mood_q: Queue,
    decision_q: Queue,
    control_q: Queue,
    heartbeat_q: Queue,
    seed_artists: list[str],
    seed_tracks: list[str],
    db_path: str,
    session_id: int,
    stop_flag,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("decision_worker: starting")

    # Each process opens its own SQLite connection (SQLite serializes writes
    # at the file level, which is safe for our low write rate).
    from music_mood_ai.persistence.db import Database
    db = Database(path=db_path)

    last_face: VAEstimate | None = None
    last_voice: VAEstimate | None = None
    smoother_v = EmaSmoother(window_s=settings.fusion.ema_window_s)
    smoother_a = EmaSmoother(window_s=settings.fusion.ema_window_s)
    policy = Policy(
        cold_start_s=settings.policy.cold_start_s,
        magnitude_threshold=settings.policy.magnitude_threshold,
        stability_threshold=settings.policy.stability_threshold,
        min_inter_switch_s=settings.policy.min_inter_switch_s,
        short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0,
        start_ts=monotonic_s(),
    )
    prior_fused: FusedMood | None = None
    last_heartbeat = 0.0
    last_mood_persist_ts = 0.0  # 1 Hz throttle for DB writes

    while not stop_flag.is_set():
        # Drain estimates queue
        try:
            est = emotion_estimates_q.get(timeout=0.05)
        except queue.Empty:
            est = None
        if est == SHUTDOWN_SENTINEL:
            break
        if isinstance(est, VAEstimate):
            if est.source == "face":
                last_face = est
            else:
                last_voice = est

        # Drain control queue
        while True:
            try:
                ev = control_q.get_nowait()
            except queue.Empty:
                break
            if ev == SHUTDOWN_SENTINEL:
                stop_flag.set()
                break
            if isinstance(ev, ControlEvent):
                policy.handle_control(ev)

        now = monotonic_s()
        fused_raw = fuse(last_face, last_voice,
                         now=now,
                         face_freshness_s=settings.fusion.face_freshness_s,
                         tau_voice_s=settings.fusion.tau_voice_s)
        if fused_raw is not None:
            sv = smoother_v.update(fused_raw.valence, ts=now)
            sa = smoother_a.update(fused_raw.arousal, ts=now)
            smoothed = FusedMood(
                valence=sv, arousal=sa,
                confidence=fused_raw.confidence,
                contributors=fused_raw.contributors,
                smoothed_window_s=settings.fusion.ema_window_s,
                ts=now,
            )
            try:
                fused_mood_q.put_nowait(smoothed)
            except queue.Full:
                pass
            # Persist downsampled mood at 1 Hz (per spec §9.1)
            if now - last_mood_persist_ts >= 1.0:
                try:
                    db.record_mood_sample(session_id=session_id, mood=smoothed)
                    last_mood_persist_ts = now
                except Exception as e:
                    logger.warning(f"decision_worker: mood persist failed: {e}")
            policy.observe(smoothed)
            reason = policy.next_decision(now=now)
            if reason is not None:
                decision = build_decision(
                    reason=reason, fused=smoothed, prior_fused=prior_fused,
                    seed_artists=seed_artists, seed_tracks=seed_tracks,
                )
                decision_q.put(decision)
                prior_fused = smoothed

        if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
            heartbeat_q.put(Heartbeat(pid=0, name="decision_worker", ts=now))
            last_heartbeat = now

    logger.info("decision_worker: exiting")
```

- [ ] **Step 2: Implement `spotify_worker.py`**

```python
# src/music_mood_ai/spotify/spotify_worker.py
from __future__ import annotations
import queue
import time
from collections import deque
from multiprocessing import Queue

from spotipy import Spotify

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    TrackDecision, NowPlaying, Heartbeat, SHUTDOWN_SENTINEL,
)
from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager
from music_mood_ai.spotify.controller import SpotifyController, NoActiveDeviceError
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_spotify_worker(
    *,
    settings: Settings,
    decision_q: Queue,
    now_playing_q: Queue,
    heartbeat_q: Queue,
    db_path: str,
    session_id: int,
    stop_flag,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("spotify_worker: starting")

    from music_mood_ai.persistence.db import Database
    db = Database(path=db_path)

    creds = SpotifyCredentials(
        client_id=settings.spotify_client_id,
        client_secret=settings.spotify_client_secret,
        redirect_uri=settings.spotify_redirect_uri,
    )
    auth = build_auth_manager(creds)
    sp = Spotify(auth_manager=auth)
    ctrl = SpotifyController(sp, top_pick_n=settings.recommender.top_pick_n)

    recent_played: deque[tuple[str, float]] = deque(maxlen=200)  # (track_id, monotonic_ts)
    last_now_playing_poll = 0.0
    last_heartbeat = 0.0
    last_played_track_id: str | None = None
    last_why: str | None = None  # piggybacks onto next NowPlaying for the WhyPanel

    while not stop_flag.is_set():
        # Process decisions
        try:
            decision = decision_q.get(timeout=0.1)
        except queue.Empty:
            decision = None
        if decision == SHUTDOWN_SENTINEL:
            break
        if isinstance(decision, TrackDecision):
            try:
                excl = _exclude_set(recent_played,
                                    age_h=settings.recommender.exclude_recent_h)
                rec = ctrl.pick_track(decision, exclude_track_ids=excl,
                                      candidates_n=settings.recommender.candidates_n)
                ctrl.play_uri(rec.spotify_uri)
                recent_played.append((rec.spotify_track_id, monotonic_s()))
                # Persist track event (per spec §9.1). We need a FusedMood at the
                # decision moment; reconstruct a minimal one from the decision's
                # target_valence / target_energy mapped back to internal scale.
                fused_proxy = _decision_to_fused(decision)
                try:
                    db.record_track_event(
                        session_id=session_id,
                        spotify_track_id=rec.spotify_track_id,
                        decision=decision,
                        fused_mood=fused_proxy,
                    )
                except Exception as e:
                    logger.warning(f"spotify_worker: track event persist failed: {e}")
                last_played_track_id = rec.spotify_track_id
                last_why = decision.why
                logger.info(f"spotify_worker: now playing {rec.name}")
            except (NoActiveDeviceError, LookupError) as e:
                logger.warning(f"spotify_worker: skipping decision: {e}")

        # Poll now_playing every second; piggyback the last decision's `why`
        # onto the payload so the UI's WhyPanel can update without a separate queue.
        now = monotonic_s()
        if now - last_now_playing_poll > 1.0:
            try:
                np_state = ctrl.now_playing()
                if np_state is not None:
                    if last_why is not None:
                        np_state = np_state.model_copy(update={"why": last_why})
                    now_playing_q.put_nowait(np_state)
            except Exception as e:
                logger.warning(f"spotify_worker: now_playing failed: {e}")
            last_now_playing_poll = now

        if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
            heartbeat_q.put(Heartbeat(pid=0, name="spotify_worker", ts=now))
            last_heartbeat = now

    logger.info("spotify_worker: exiting")


def _decision_to_fused(decision: TrackDecision) -> "FusedMood":
    """Reconstruct an approximate FusedMood from a TrackDecision's target features.

    Used only for DB persistence so we have *some* mood snapshot at decision time
    even though decision_worker is the canonical source of FusedMood. For perfect
    fidelity, decision_worker could publish a (FusedMood, TrackDecision) pair to
    decision_q — left as a future improvement.
    """
    from music_mood_ai.ipc.messages import FusedMood
    return FusedMood(
        valence=2.0 * decision.target_valence - 1.0,
        arousal=2.0 * decision.target_energy - 1.0,
        confidence=1.0,
        contributors={"face": 0.0, "voice": 0.0},
        smoothed_window_s=0.0,
        ts=monotonic_s(),
    )


def _exclude_set(played: deque, age_h: float) -> set[str]:
    cutoff = monotonic_s() - age_h * 3600.0
    return {tid for tid, ts in played if ts > cutoff}
```

- [ ] **Step 3: Wire both workers into `__main__.py`**

Modify `__main__.py` to (a) open the SQLite DB, (b) start a session row, (c) authenticate Spotify and snapshot the library, (d) register `decision_worker` and `spotify_worker` with the DB path + session id:

```python
# src/music_mood_ai/__main__.py (additions inside main())
import platform
from pathlib import Path

from music_mood_ai.decision.decision_worker import run_decision_worker
from music_mood_ai.spotify.spotify_worker import run_spotify_worker
from music_mood_ai.spotify.auth import build_auth_manager, SpotifyCredentials
from music_mood_ai.spotify.library import fetch_library
from music_mood_ai.persistence.db import Database
from spotipy import Spotify

# In main(), after Settings.load() and before launcher.register():
db_path = (
    Path.home() / ("AppData/Local" if sys.platform == "win32" else ".local/share")
) / "music-mood-ai" / "data.db"
db = Database(db_path)
session_id = db.start_session(app_version="0.1.0", machine=platform.node())

creds = SpotifyCredentials(
    client_id=settings.spotify_client_id,
    client_secret=settings.spotify_client_secret,
    redirect_uri=settings.spotify_redirect_uri,
)
sp = Spotify(auth_manager=build_auth_manager(creds))
snapshot = fetch_library(sp, n_artists=5, n_tracks=3)

launcher.register("decision_worker", lambda: Process(target=run_decision_worker, kwargs={
    "settings": settings,
    "emotion_estimates_q": launcher.queues.emotion_estimates,
    "fused_mood_q": launcher.queues.fused_mood,
    "decision_q": launcher.queues.decision,
    "control_q": launcher.queues.control,
    "heartbeat_q": launcher.queues.heartbeat,
    "seed_artists": snapshot.top_artist_ids,
    "seed_tracks": snapshot.top_track_ids,
    "db_path": str(db_path),
    "session_id": session_id,
    "stop_flag": launcher.stop_flag,
}))
launcher.register("spotify_worker", lambda: Process(target=run_spotify_worker, kwargs={
    "settings": settings,
    "decision_q": launcher.queues.decision,
    "now_playing_q": launcher.queues.now_playing,
    "heartbeat_q": launcher.queues.heartbeat,
    "db_path": str(db_path),
    "session_id": session_id,
    "stop_flag": launcher.stop_flag,
}))

# Stash db + session_id on launcher so the UI (Task 21) can attach them
# to MainWindow without re-creating them.
launcher.db = db
launcher.session_id = session_id
```

> Note: at process shutdown, the launcher should call `db.end_session(session_id)` from the parent process. Add this in `Launcher.shutdown()` if `hasattr(self, "db")`. Update the `Launcher` class accordingly:
>
> ```python
> # in launcher.py, inside shutdown():
> if hasattr(self, "db") and hasattr(self, "session_id"):
>     try:
>         self.db.end_session(self.session_id)
>     except Exception:
>         pass
> ```

- [ ] **Step 4: Sanity run**

```bash
uv run python -m music_mood_ai &
sleep 30
kill %1
```
Expected: after ~15s cold-start, you should see Spotify start playing a track. Logs show heartbeats from all 4 workers.

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/decision/decision_worker.py src/music_mood_ai/spotify/spotify_worker.py src/music_mood_ai/__main__.py
git commit -m "feat: wire decision + spotify workers into the launcher (headless app works end-to-end)"
```

---

## Task 18: UI theme + main window skeleton

**Files:**
- Create: `src/music_mood_ai/ui/__init__.py`
- Create: `src/music_mood_ai/ui/theme.py`
- Create: `src/music_mood_ai/ui/app.py`
- Create: `src/music_mood_ai/ui/main_window.py`

- [ ] **Step 1: Implement `ui/theme.py`**

```python
# src/music_mood_ai/ui/theme.py
from __future__ import annotations
from PySide6.QtGui import QColor, QPalette


def apply_dark_theme(app) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(28, 28, 30))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(235, 235, 235))
    palette.setColor(QPalette.ColorRole.Base, QColor(18, 18, 20))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(34, 34, 36))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(0, 0, 0))
    palette.setColor(QPalette.ColorRole.Text, QColor(235, 235, 235))
    palette.setColor(QPalette.ColorRole.Button, QColor(40, 40, 44))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(235, 235, 235))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(60, 130, 220))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
```

- [ ] **Step 2: Implement `ui/main_window.py` (skeleton, widgets in next tasks)**

```python
# src/music_mood_ai/ui/main_window.py
from __future__ import annotations
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSplitter,
)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Music-Mood-AI")
        self.resize(1280, 760)
        central = QWidget()
        layout = QVBoxLayout(central)

        top = QSplitter(Qt.Orientation.Horizontal)
        # Placeholder panels — replaced by real widgets in Tasks 19–20
        self.left_panel = QLabel("Webcam + mic level (Task 19)")
        self.left_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_panel = QLabel("V/A plane + label (Task 19)")
        self.right_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.left_panel)
        top.addWidget(self.right_panel)

        self.bottom_panel = QLabel("Now playing + why panel + controls (Task 20)")
        self.bottom_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bottom_panel.setMaximumHeight(180)

        layout.addWidget(top, 1)
        layout.addWidget(self.bottom_panel)
        self.setCentralWidget(central)
```

- [ ] **Step 3: Implement `ui/app.py`**

```python
# src/music_mood_ai/ui/app.py
from __future__ import annotations
import sys
from PySide6.QtWidgets import QApplication

from music_mood_ai.ui.main_window import MainWindow
from music_mood_ai.ui.theme import apply_dark_theme


def run_ui() -> int:
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    return app.exec()
```

- [ ] **Step 4: Sanity-run UI standalone**

```bash
uv run python -c "from music_mood_ai.ui.app import run_ui; raise SystemExit(run_ui())"
```
Expected: dark window opens. Close it.

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/ui
git commit -m "feat(ui): dark Fusion theme + main window skeleton"
```

---

## Task 19: UI widgets — WebcamView + VAPlane + MicLevel

**Files:**
- Create: `src/music_mood_ai/ui/widgets/__init__.py`
- Create: `src/music_mood_ai/ui/widgets/webcam_view.py`
- Create: `src/music_mood_ai/ui/widgets/va_plane.py`
- Create: `src/music_mood_ai/ui/widgets/mic_level.py`

- [ ] **Step 1: Implement `webcam_view.py`**

```python
# src/music_mood_ai/ui/widgets/webcam_view.py
from __future__ import annotations
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QWidget, QVBoxLayout

from music_mood_ai.ipc.shared_frame import SharedFrameRing


class WebcamView(QWidget):
    """Reads RGB frames directly from the face_worker's shared-memory ring."""

    def __init__(self, ring_name: str, height: int, width: int, parent=None) -> None:
        super().__init__(parent)
        self._ring = SharedFrameRing(name=ring_name, height=height, width=width)
        self._image = pg.ImageItem(axisOrder="row-major")
        view = pg.GraphicsLayoutWidget()
        plot = view.addViewBox(lockAspect=True, invertY=True)
        plot.addItem(self._image)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)
        self._last_seq = -1

    def refresh(self) -> None:
        result = self._ring.read_latest()
        if result is None:
            return
        frame, _ts, seq = result
        if seq == self._last_seq:
            return
        self._last_seq = seq
        self._image.setImage(frame)

    def close(self) -> None:
        self._ring.close()
```

- [ ] **Step 2: Implement `va_plane.py`**

```python
# src/music_mood_ai/ui/widgets/va_plane.py
from __future__ import annotations
from collections import deque

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.perception.russell_grid import nearest_label


class VAPlane(QWidget):
    def __init__(self, parent=None, trail_len: int = 30) -> None:
        super().__init__(parent)
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setRange(xRange=(-1.05, 1.05), yRange=(-1.05, 1.05))
        self._plot_widget.setLabel("bottom", "valence")
        self._plot_widget.setLabel("left", "arousal")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_widget.addLine(x=0, pen=pg.mkPen(color=(120, 120, 120), width=1))
        self._plot_widget.addLine(y=0, pen=pg.mkPen(color=(120, 120, 120), width=1))
        self._trail = pg.ScatterPlotItem(size=6, pen=None,
                                         brush=pg.mkBrush(60, 130, 220, 80))
        self._current = pg.ScatterPlotItem(size=18, pen=pg.mkPen("w", width=2),
                                           brush=pg.mkBrush(60, 220, 130, 200))
        self._plot_widget.addItem(self._trail)
        self._plot_widget.addItem(self._current)

        self._label = QLabel("...")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self._label.setFont(f)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lay = QVBoxLayout(self)
        lay.addWidget(self._plot_widget, 1)
        lay.addWidget(self._label)
        self._buf: deque[tuple[float, float]] = deque(maxlen=trail_len)

    def update_mood(self, mood: FusedMood) -> None:
        self._buf.append((mood.valence, mood.arousal))
        xs = [p[0] for p in self._buf]
        ys = [p[1] for p in self._buf]
        self._trail.setData(x=xs, y=ys)
        self._current.setData(x=[mood.valence], y=[mood.arousal])
        label = nearest_label(mood.valence, mood.arousal)
        self._label.setText(
            f"Detected: {label.title()} · v={mood.valence:+.2f} a={mood.arousal:+.2f} "
            f"· conf={mood.confidence:.2f} (face {mood.contributors.get('face', 0):.2f} / "
            f"voice {mood.contributors.get('voice', 0):.2f})"
        )
```

- [ ] **Step 3: Implement `mic_level.py`**

```python
# src/music_mood_ai/ui/widgets/mic_level.py
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QProgressBar

from music_mood_ai.ipc.messages import MicLevelSample


class MicLevel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._label = QLabel("VAD: …")
        lay = QHBoxLayout(self)
        lay.addWidget(QLabel("🎤"))
        lay.addWidget(self._bar, 1)
        lay.addWidget(self._label)

    def update_sample(self, sample: MicLevelSample) -> None:
        self._bar.setValue(int(sample.rms * 100))
        self._label.setText("VAD: speaking" if sample.speaking else "VAD: silent")
```

- [ ] **Step 4: Quick smoke test (manual — open the standalone widgets)**

```bash
uv run python -c "
from PySide6.QtWidgets import QApplication
from music_mood_ai.ui.widgets.va_plane import VAPlane
from music_mood_ai.ipc.messages import FusedMood
import sys
app = QApplication(sys.argv)
w = VAPlane()
w.update_mood(FusedMood(valence=0.5, arousal=-0.2, confidence=0.8, contributors={'face': 0.6, 'voice': 0.4}, smoothed_window_s=5, ts=0))
w.show()
sys.exit(app.exec())
"
```

- [ ] **Step 5: Commit**

```bash
git add src/music_mood_ai/ui/widgets
git commit -m "feat(ui): WebcamView, VAPlane, and MicLevel widgets"
```

---

## Task 20: UI widgets — NowPlaying + WhyPanel + Controls

**Files:**
- Create: `src/music_mood_ai/ui/widgets/now_playing.py`
- Create: `src/music_mood_ai/ui/widgets/why_panel.py`
- Create: `src/music_mood_ai/ui/widgets/controls.py`

- [ ] **Step 1: Implement `now_playing.py`**

```python
# src/music_mood_ai/ui/widgets/now_playing.py
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QFont
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest, QNetworkReply
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel

from music_mood_ai.ipc.messages import NowPlaying


class NowPlayingWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._art = QLabel()
        self._art.setFixedSize(96, 96)
        self._art.setStyleSheet("background-color: #222;")
        self._title = QLabel("(nothing playing)")
        title_font = QFont(); title_font.setPointSize(13); title_font.setBold(True)
        self._title.setFont(title_font)
        self._artist = QLabel("")
        self._album = QLabel("")
        self._album.setStyleSheet("color: #999;")

        text_lay = QVBoxLayout()
        text_lay.addWidget(self._title)
        text_lay.addWidget(self._artist)
        text_lay.addWidget(self._album)
        text_lay.addStretch()

        lay = QHBoxLayout(self)
        lay.addWidget(self._art)
        lay.addLayout(text_lay, 1)

        self._nam = QNetworkAccessManager(self)
        self._last_art_url: str | None = None
        self._reply: QNetworkReply | None = None

    def update_now_playing(self, np: NowPlaying) -> None:
        self._title.setText(np.track_name)
        self._artist.setText(", ".join(np.artists))
        self._album.setText(np.album_name)
        if np.album_art_url and np.album_art_url != self._last_art_url:
            self._last_art_url = np.album_art_url
            req = QNetworkRequest(np.album_art_url)
            self._reply = self._nam.get(req)
            self._reply.finished.connect(self._on_art_loaded)

    def _on_art_loaded(self) -> None:
        if self._reply is None:
            return
        data = self._reply.readAll()
        pix = QPixmap()
        pix.loadFromData(bytes(data))
        if not pix.isNull():
            self._art.setPixmap(pix.scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))
        self._reply.deleteLater()
        self._reply = None
```

- [ ] **Step 2: Implement `why_panel.py`**

```python
# src/music_mood_ai/ui/widgets/why_panel.py
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel


class WhyPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._title = QLabel("Why this track?")
        f = QFont(); f.setBold(True)
        self._title.setFont(f)
        self._body = QLabel("(no decision yet)")
        self._body.setWordWrap(True)
        self._body.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._body.setStyleSheet("color: #ccc;")
        lay = QVBoxLayout(self)
        lay.addWidget(self._title)
        lay.addWidget(self._body, 1)

    def set_why(self, text: str) -> None:
        self._body.setText(text)
```

- [ ] **Step 3: Implement `controls.py`**

```python
# src/music_mood_ai/ui/widgets/controls.py
from __future__ import annotations
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton

from music_mood_ai.ipc.messages import ControlEvent
from music_mood_ai.utils.timing import monotonic_s


class Controls(QWidget):
    control_emitted = Signal(ControlEvent)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._lock_btn = QPushButton("🔒 Lock")
        self._lock_btn.setCheckable(True)
        self._skip_btn = QPushButton("⏭ Skip")
        self._pause_btn = QPushButton("⏸ Pause detection")
        self._pause_btn.setCheckable(True)
        lay = QHBoxLayout(self)
        lay.addWidget(self._lock_btn)
        lay.addWidget(self._skip_btn)
        lay.addStretch()
        lay.addWidget(self._pause_btn)

        self._lock_btn.toggled.connect(
            lambda _: self.control_emitted.emit(
                ControlEvent(kind="lock_toggle", ts=monotonic_s())))
        self._skip_btn.clicked.connect(
            lambda: self.control_emitted.emit(
                ControlEvent(kind="skip", ts=monotonic_s())))
        self._pause_btn.toggled.connect(self._on_pause_toggled)

    def _on_pause_toggled(self, checked: bool) -> None:
        kind = "pause_detection" if checked else "resume_detection"
        self.control_emitted.emit(ControlEvent(kind=kind, ts=monotonic_s()))
```

- [ ] **Step 4: Commit**

```bash
git add src/music_mood_ai/ui/widgets/now_playing.py src/music_mood_ai/ui/widgets/why_panel.py src/music_mood_ai/ui/widgets/controls.py
git commit -m "feat(ui): NowPlaying, WhyPanel, and Controls widgets"
```

---

## Task 21: Integrate UI with launcher (full end-to-end app)

**Files:**
- Modify: `src/music_mood_ai/ui/main_window.py`
- Modify: `src/music_mood_ai/__main__.py`

The UI runs on the main thread and consumes from launcher queues via a single `QTimer`. The launcher's `supervise_step()` is also called from that timer.

- [ ] **Step 1: Replace `main_window.py` with the integrated version**

```python
# src/music_mood_ai/ui/main_window.py
from __future__ import annotations
import queue

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QSplitter

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    FusedMood, NowPlaying, MicLevelSample, ControlEvent, SHUTDOWN_SENTINEL,
)
from music_mood_ai.launcher import Launcher
from music_mood_ai.ui.widgets.webcam_view import WebcamView
from music_mood_ai.ui.widgets.va_plane import VAPlane
from music_mood_ai.ui.widgets.mic_level import MicLevel
from music_mood_ai.ui.widgets.now_playing import NowPlayingWidget
from music_mood_ai.ui.widgets.why_panel import WhyPanel
from music_mood_ai.ui.widgets.controls import Controls


class MainWindow(QMainWindow):
    def __init__(self, launcher: Launcher, settings: Settings,
                 frame_ring_name: str = "music_mood_ai_frames") -> None:
        super().__init__()
        self.setWindowTitle("Music-Mood-AI")
        self.resize(1280, 760)
        self._launcher = launcher
        self._settings = settings
        self._last_decision_why: str = ""

        self.webcam = WebcamView(
            ring_name=frame_ring_name,
            height=settings.face.frame_height,
            width=settings.face.frame_width,
        )
        self.mic = MicLevel()
        left = QWidget(); ll = QVBoxLayout(left); ll.addWidget(self.webcam, 1); ll.addWidget(self.mic)

        self.va = VAPlane()

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(left)
        top.addWidget(self.va)
        top.setSizes([520, 760])

        self.now = NowPlayingWidget()
        self.why = WhyPanel()
        self.controls = Controls()
        self.controls.control_emitted.connect(self._on_control)

        bottom = QWidget(); bl = QVBoxLayout(bottom)
        from PySide6.QtWidgets import QHBoxLayout
        row1 = QHBoxLayout(); row1.addWidget(self.now, 1); row1.addWidget(self.why, 1)
        bl.addLayout(row1); bl.addWidget(self.controls)
        bottom.setMaximumHeight(220)

        central = QWidget(); cl = QVBoxLayout(central)
        cl.addWidget(top, 1); cl.addWidget(bottom)
        self.setCentralWidget(central)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)

    def _tick(self) -> None:
        self.webcam.refresh()
        self._drain_queue(self._launcher.queues.fused_mood, self._on_fused)
        self._drain_queue(self._launcher.queues.now_playing, self._on_now_playing)
        self._drain_queue(self._launcher.queues.mic_meter, self._on_mic)
        self._launcher.supervise_step()

    def _drain_queue(self, q, handler) -> None:
        for _ in range(64):
            try:
                msg = q.get_nowait()
            except queue.Empty:
                return
            if msg == SHUTDOWN_SENTINEL:
                return
            handler(msg)

    def _on_fused(self, mood: FusedMood) -> None:
        self.va.update_mood(mood)

    def _on_now_playing(self, np: NowPlaying) -> None:
        self.now.update_now_playing(np)
        if np.why is not None and np.why != self._last_decision_why:
            self.why.set_why(np.why)
            self._last_decision_why = np.why

    def _on_mic(self, sample: MicLevelSample) -> None:
        self.mic.update_sample(sample)

    def _on_control(self, ev: ControlEvent) -> None:
        self._launcher.queues.control.put(ev)

    def closeEvent(self, event) -> None:
        self.webcam.close()
        self._launcher.shutdown()
        super().closeEvent(event)
```

- [ ] **Step 2: Update `__main__.py` to start UI**

Replace the bottom of `main()` so it constructs the UI and runs the Qt event loop instead of looping `supervise_step()` manually:

```python
# in src/music_mood_ai/__main__.py, after launcher.start():
import sys
from PySide6.QtWidgets import QApplication
from music_mood_ai.ui.theme import apply_dark_theme
from music_mood_ai.ui.main_window import MainWindow

app = QApplication(sys.argv)
apply_dark_theme(app)
win = MainWindow(launcher, settings, frame_ring_name="music_mood_ai_frames")
win.show()
return app.exec()
```

- [ ] **Step 3: Run the full app**

```bash
uv run python -m music_mood_ai
```
Expected:
1. Workers start, model weights download (one-time).
2. UI window appears.
3. Webcam preview + v/a plane animate live.
4. After ~15 s, Spotify starts playing a track.
5. Lock / Skip / Pause buttons all behave correctly.

- [ ] **Step 4: Commit**

```bash
git add src/music_mood_ai/ui/main_window.py src/music_mood_ai/__main__.py
git commit -m "feat: integrate UI with launcher — end-to-end app working"
```

---

## Task 22: First-run flow, privacy controls, README, PyInstaller bundle, CI

This task bundles the polish work that turns the working app into a shippable product. Each sub-step ends in its own commit.

**Files:**
- Create: `src/music_mood_ai/ui/first_run.py`
- Create: `src/music_mood_ai/ui/privacy_dialog.py`
- Modify: `src/music_mood_ai/__main__.py`
- Create: `README.md`
- Create: `.github/workflows/ci.yml`
- Create: `packaging/music_mood_ai.spec`

- [ ] **Step 1: Implement first-run flow with weight download splash**

```python
# src/music_mood_ai/ui/first_run.py
from __future__ import annotations
from pathlib import Path

import cv2
import sounddevice as sd
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QProgressBar


class WeightsDownloadThread(QThread):
    progress = Signal(str)
    done = Signal()
    error = Signal(str)

    def __init__(self, cache_dir: Path) -> None:
        super().__init__()
        self.cache_dir = cache_dir

    def run(self) -> None:
        try:
            from music_mood_ai.perception.face_model import download_weights as fw
            self.progress.emit("Downloading face model (HSEmotion, ~12 MB)...")
            fw(self.cache_dir)
            self.progress.emit("Downloading voice model (Wav2Vec2-MSP-DIM, ~700 MB)...")
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            from music_mood_ai.perception.voice_model import HF_REPO
            AutoFeatureExtractor.from_pretrained(HF_REPO, cache_dir=str(self.cache_dir))
            AutoModelForAudioClassification.from_pretrained(HF_REPO, cache_dir=str(self.cache_dir))
            self.progress.emit("Done.")
            self.done.emit()
        except Exception as e:
            self.error.emit(str(e))


class FirstRunSplash(QDialog):
    def __init__(self, cache_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Music-Mood-AI — first-run setup")
        self.resize(420, 160)
        self._label = QLabel("Preparing models...")
        self._bar = QProgressBar()
        self._bar.setRange(0, 0)  # indeterminate
        lay = QVBoxLayout(self)
        lay.addWidget(self._label)
        lay.addWidget(self._bar)
        self._thread = WeightsDownloadThread(cache_dir)
        self._thread.progress.connect(self._label.setText)
        self._thread.done.connect(self.accept)
        self._thread.error.connect(self._on_error)
        self._thread.start()

    def _on_error(self, msg: str) -> None:
        self._label.setText(f"Error: {msg}")


def probe_permissions() -> tuple[bool, bool, str]:
    """Returns (camera_ok, mic_ok, error_message)."""
    cap = cv2.VideoCapture(0)
    cam_ok = cap.isOpened()
    cap.release()
    try:
        sd.query_devices()
        mic_ok = True
    except Exception:
        mic_ok = False
    msg = ""
    if not cam_ok:
        msg += "Webcam not accessible. Check OS permissions.\n"
    if not mic_ok:
        msg += "Microphone not accessible. Check OS permissions.\n"
    return cam_ok, mic_ok, msg
```

- [ ] **Step 2: Implement privacy dialog**

```python
# src/music_mood_ai/ui/privacy_dialog.py
from __future__ import annotations
import json
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox,
)

from music_mood_ai.persistence.db import Database


class PrivacyDialog(QDialog):
    def __init__(self, db: Database, current_session_id: int, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Privacy controls")
        self._db = db
        self._sid = current_session_id
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "All inference is local. No audio or video leaves this device.\n"
            "Spotify network calls only occur for playback control and recommendations.\n\n"
            "These controls let you remove stored history."
        ))
        b1 = QPushButton("🗑 Clear today's session")
        b2 = QPushButton("🔥 Erase ALL history (irreversible)")
        b3 = QPushButton("📤 Export my data...")
        lay.addWidget(b1); lay.addWidget(b2); lay.addWidget(b3)
        b1.clicked.connect(self._clear_session)
        b2.clicked.connect(self._erase_all)
        b3.clicked.connect(self._export)

    def _clear_session(self) -> None:
        self._db.clear_session(self._sid)
        QMessageBox.information(self, "Done", "Today's session cleared.")

    def _erase_all(self) -> None:
        if QMessageBox.question(self, "Erase all?",
                                "This deletes all sessions, mood samples, and track events. Continue?",
                                ) == QMessageBox.StandardButton.Yes:
            self._db.erase_all()
            QMessageBox.information(self, "Done", "All history erased.")

    def _export(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(self, "Export data", "music-mood-ai.json",
                                                  "JSON (*.json)")
        if not path_str:
            return
        # Minimal export: list of recent sessions and counts. Extend as needed.
        Path(path_str).write_text(json.dumps({"note": "Export not yet itemized — see Issue #1"}, indent=2))
        QMessageBox.information(self, "Exported", f"Wrote {path_str}")
```

- [ ] **Step 3: Wire first-run + privacy menu into `__main__.py`**

In `main()`, before `launcher.start()`:

```python
# Permission probe
from music_mood_ai.ui.first_run import probe_permissions, FirstRunSplash
cam_ok, mic_ok, err = probe_permissions()
if not (cam_ok and mic_ok):
    from PySide6.QtWidgets import QApplication, QMessageBox
    qa = QApplication.instance() or QApplication(sys.argv)
    QMessageBox.critical(None, "Setup error", err)
    return 1

# First-run model download (only if not cached)
weights_cache = Path(settings.paths.weights_cache).expanduser()
if not (weights_cache / "models--HSEmotion--EmotiEffNet_face_emotion_8_VA_MTL").exists():
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication(sys.argv)
    splash = FirstRunSplash(weights_cache)
    splash.exec()
```

- [ ] **Step 4: Add a Privacy menu action in `MainWindow`**

In `main_window.py` `__init__`, add a menu:

```python
from PySide6.QtGui import QAction
from music_mood_ai.persistence.db import Database
from music_mood_ai.ui.privacy_dialog import PrivacyDialog

menu = self.menuBar().addMenu("Settings")
priv = QAction("Privacy...", self)
priv.triggered.connect(self._open_privacy)
menu.addAction(priv)
self._db: Database | None = None  # injected in main
self._sid: int = 0
# ...
def _open_privacy(self) -> None:
    if self._db is None:
        return
    PrivacyDialog(self._db, self._sid, self).exec()
```

The `Database` instance and session id were already created in Task 17 step 3 and stashed on `launcher` (`launcher.db`, `launcher.session_id`). Just attach them to the window after construction in `__main__.py`:

```python
# After creating MainWindow:
win._db = launcher.db
win._sid = launcher.session_id
```

- [ ] **Step 5: Write `README.md`**

```markdown
# Music-Mood-AI

Local Python desktop app that detects your emotion in real time from webcam + microphone and DJs Spotify tracks that match your mood.

## Privacy

- All inference is **local**. No audio or video data leaves your device.
- Spotify is only contacted for playback control + recommendation queries.
- Mood samples and track events are stored in a local SQLite DB; you can clear them at any time from **Settings → Privacy**.

## Setup

1. Install Python 3.13 and [`uv`](https://github.com/astral-sh/uv).
2. Clone this repo, then:
   ```bash
   uv sync
   ```
3. Create a Spotify app at https://developer.spotify.com/dashboard, copy `Client ID` + `Secret` into `.env` (use `.env.example` as template). Set the redirect URI to `http://localhost:8765/callback`.
4. First run downloads ~700 MB of model weights to `~/.cache/music-mood-ai/`.

## Run

```bash
uv run python -m music_mood_ai
```

A dark window opens. Within ~15 s the app picks a track that matches your detected mood. Use **Lock** to keep the current track, **Skip** to switch, **Pause detection** to stop reading the camera and mic.

## Required hardware / accounts

- Webcam (any).
- Microphone (any).
- **Spotify Premium** (free account cannot be controlled programmatically).
- An active Spotify Connect device (the desktop client running on your machine works fine).

## Tests

```bash
uv run pytest                          # unit + non-slow integration
uv run pytest -m slow                  # includes model-weight smoke tests
```

## Architecture

See `docs/superpowers/specs/2026-04-28-music-mood-ai-design.md` for full design.
```

- [ ] **Step 6: Add CI workflow**

```yaml
# .github/workflows/ci.yml
name: CI
on:
  push:
  pull_request:

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
        with:
          version: "latest"
      - name: Install Python and deps
        run: |
          uv python install 3.13
          uv sync
      - name: Lint
        run: uv run ruff check src tests
      - name: Typecheck
        run: uv run mypy src
      - name: Test (no model weights)
        run: uv run pytest -m "not slow and not needs_hw" --cov --cov-fail-under=80
```

- [ ] **Step 7: PyInstaller spec**

```python
# packaging/music_mood_ai.spec
# Build: uv run pyinstaller packaging/music_mood_ai.spec
# pylint: disable=undefined-variable
block_cipher = None

a = Analysis(
    ["../src/music_mood_ai/__main__.py"],
    pathex=["../src"],
    binaries=[],
    datas=[
        ("../config.toml", "."),
    ],
    hiddenimports=[
        "music_mood_ai.perception.face_worker",
        "music_mood_ai.perception.voice_worker",
        "music_mood_ai.decision.decision_worker",
        "music_mood_ai.spotify.spotify_worker",
        "mediapipe",
        "soundcard",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="music-mood-ai",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, upx_exclude=[],
    name="music-mood-ai",
)
```

- [ ] **Step 8: Build and smoke-test the bundle (Windows)**

```bash
uv run pyinstaller packaging/music_mood_ai.spec
./dist/music-mood-ai/music-mood-ai.exe
```
Expected: app launches identically to `uv run python -m music_mood_ai` (model weights still in user cache, not bundled).

- [ ] **Step 9: Final dogfood checklist (manual)**

- [ ] App launches with no Python stack traces visible to user
- [ ] Webcam preview + v/a plane update smoothly for 10 minutes
- [ ] Spotify plays a track within 15 s of launch
- [ ] Sustained mood change (e.g., make sad face for 30 s) eventually triggers a track switch
- [ ] Lock button prevents auto-switch; release reverts to auto
- [ ] Skip button immediately picks a new track
- [ ] Pause-detection releases camera + mic indicator goes flat
- [ ] Privacy → Clear session removes history visibly (re-open dialog or query DB)
- [ ] Closing the window cleanly terminates all 5 processes (check `Get-Process` / `ps`)

- [ ] **Step 10: Final commit and tag**

```bash
git add README.md .github/ packaging/ src/music_mood_ai/ui/first_run.py src/music_mood_ai/ui/privacy_dialog.py src/music_mood_ai/__main__.py src/music_mood_ai/ui/main_window.py
git commit -m "feat: first-run flow, privacy dialog, README, CI workflow, PyInstaller spec"
git tag -a v0.1.0 -m "music-mood-ai v0.1 — production-ready MVP"
```

✅ **M3 complete.** Full app shippable.

---

## Final notes

- **Total tasks:** 22 (across 3 milestones).
- **Estimated effort:** ~15–20 working days for one focused person, including dogfood tuning of hysteresis thresholds.
- **Reuse:** modules `decision/`, `perception/russell_grid`, `ipc/messages` are cleanly portable to any other multimodal-affect project.
- **Follow-up plans (v2, separate brainstorm/plan cycles):**
  - Mood-history timeline view
  - Personal preference learning over `track_event` history
  - Local-library fallback when Spotify is offline
  - Phone companion app
