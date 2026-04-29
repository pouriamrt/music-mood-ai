# Music-Mood-AI — Design Spec

**Date:** 2026-04-28
**Status:** Draft → pending user review
**Author:** brainstormed with Claude (Opus 4.7)

---

## 1. Overview

A local Python desktop application that detects the user's emotional state in real time from webcam (face) and microphone (voice), fuses the two signals into a continuous **valence × arousal** representation, and uses Spotify's Recommendations API to play music that matches the detected mood. The app is fully local-first: no inference, audio, or video data ever leaves the machine. Spotify network calls are limited to playback control and recommendation queries — no biometric data is uploaded.

The primary design driver is that this be **portfolio-presentable** and demonstrate non-trivial multimodal-AI systems engineering: process-isolated workers, confidence-weighted late fusion, hysteresis-based decision policy, transparency ("why this track") panel, and graceful degradation when modalities or services fail.

## 2. Goals & non-goals

### Goals

1. Real-time, low-latency emotion estimation: face at ≥ 30 fps with ≤ 30 ms per-frame latency; voice at utterance level with ≤ 0.5 s inference latency *after* a 1.5–3 s speech segment ends.
2. A **continuous mood representation** (Russell circumplex) that maps directly onto Spotify audio features.
3. **Auto-DJ** behavior with strong guardrails: hysteresis, cold-start delay, user lock, user skip, pause-detection.
4. **Explainability**: every track switch is accompanied by a human-readable reason.
5. **Privacy-first**: all inference local; no raw audio/video persisted; full data-erasure controls.
6. **Production polish**: PySide6 desktop app with a dark theme, single-binary distribution via PyInstaller.
7. ≥ 80 % unit-test coverage on the decision modules; integration tests on the perception pipelines.

### Non-goals

- Cloud inference, account systems, or any server component.
- Detecting clinical states (drowsiness, depression, stress for medical use).
- Wellness or therapy claims.
- Multi-user / face-recognition profile switching (deferred to v2).
- Local music library fallback (deferred to v2).
- Mobile or web-app companion (deferred to v2).

## 3. Architecture

### 3.1 Process topology

Five OS processes supervised by a parent **launcher**:

```mermaid
flowchart TD
    Launcher["launcher (parent)<br/>· spawns/respawns children<br/>· heartbeat health checks<br/>· graceful shutdown"]

    Launcher -->|supervises| Face["face_worker"]
    Launcher -->|supervises| Voice["voice_worker"]
    Launcher -->|supervises| Fusion["fusion + recommender"]
    Launcher -->|supervises| Spot["spotify_controller"]
    Launcher -->|supervises| UI["Qt UI (main)"]

    Face -->|VAEstimate| Fusion
    Voice -->|VAEstimate| Fusion
    Fusion -->|TrackDecision| Spot
    Fusion -->|FusedMood, why| UI
    Spot -->|playback state| UI
    UI -->|control events| Fusion
```

### 3.2 IPC

- **Control / decision messages**: one `multiprocessing.Queue` per logical channel:
  - `emotion_estimates_q` — face + voice workers → fusion
  - `fused_mood_q` — fusion → UI (smoothed `FusedMood` for the v/a plane)
  - `decision_q` — fusion → spotify_controller (`TrackDecision`)
  - `now_playing_q` — spotify_controller → UI (current track + playback state)
  - `control_q` — UI → policy (user events: lock toggle, skip, pause-detection)
  - `heartbeat_q` — every child → launcher
- **Video frames**: `multiprocessing.shared_memory` ring buffer to avoid copy overhead at 30 fps.
- **Sentinels**: every queue accepts a `ShutdownSentinel = "__SHUTDOWN__"` poisoned-pill on cooperative shutdown.

### 3.3 Lifecycle

- Children post a `Heartbeat(pid, name, ts)` every 1 s.
- Launcher kills + respawns any child silent for > 5 s (exponential backoff capped at 30 s).
- On `SIGINT`: launcher posts shutdown sentinels on every queue, `join()`s with timeout, force-kills if necessary.

### 3.4 Configuration

A single Pydantic `Settings` instance loaded from `.env` + `config.toml` is passed to every child at spawn time. No shared mutable globals. Tunables (hysteresis thresholds, cooldowns, EMA window lengths, AEC/VAD parameters) all live in `config.toml` so they can be adjusted without code changes.

### 3.5 Why multi-process (not threads or asyncio)

- Two CPU-bound ML inference loops would contend under Python's GIL.
- Process isolation contains crashes — face-model OOM does not kill voice or UI.
- Each worker is independently testable in isolation.
- Asyncio would not sidestep the GIL for CPU-bound work; `run_in_executor` is a workaround that still pays thread-context cost.

## 4. Module layout

```
music-mood-ai/
├── pyproject.toml              # uv + ruff + mypy + pytest config
├── src/music_mood_ai/
│   ├── __init__.py
│   ├── __main__.py             # `uv run python -m music_mood_ai`
│   ├── launcher.py             # supervisor, signal handling
│   ├── config.py               # Pydantic Settings
│   ├── ipc/
│   │   ├── messages.py         # all typed dataclasses crossing process boundaries
│   │   ├── shared_frame.py     # shared_memory wrapper for video frames
│   │   └── queues.py           # named queue factory + sentinel constants
│   ├── perception/
│   │   ├── face_worker.py      # MediaPipe + HSEmotion → VAEstimate
│   │   ├── voice_worker.py     # mic + AEC + VAD + Wav2Vec2 → VAEstimate
│   │   ├── russell_grid.py     # categorical → (v, a) projection (used as fallback)
│   │   └── aec.py              # WebRTC AEC wrapper + WASAPI loopback capture
│   ├── decision/
│   │   ├── fusion.py           # confidence-weighted late fusion + EMA
│   │   ├── hysteresis.py       # sustained-change detector (state machine)
│   │   ├── recommender.py      # mood → Spotify recommendation request
│   │   └── policy.py           # the auto-DJ "brain"
│   ├── spotify/
│   │   ├── auth.py             # OAuth via spotipy + keyring storage
│   │   ├── controller.py       # play/queue/skip on active device
│   │   └── library.py          # cached top artists / top tracks for seeds
│   ├── persistence/
│   │   ├── db.py               # SQLite via sqlmodel
│   │   └── models.py           # MoodSample, TrackEvent, Session
│   ├── ui/
│   │   ├── app.py              # QApplication entry
│   │   ├── main_window.py
│   │   ├── widgets/
│   │   │   ├── webcam_view.py
│   │   │   ├── va_plane.py     # pyqtgraph mood-plane with trail
│   │   │   ├── now_playing.py
│   │   │   ├── why_panel.py
│   │   │   ├── controls.py     # lock / skip / pause-detection
│   │   │   └── mic_level.py
│   │   └── theme.py            # dark Fusion palette
│   └── utils/
│       ├── logging.py          # structured logging via loguru
│       └── timing.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
└── docs/
    └── superpowers/specs/2026-04-28-music-mood-ai-design.md
```

Public surface of each subpackage is a small `__init__.py` re-export; internals stay private. `perception/` and `decision/` know nothing about Qt or Spotify; `ui/` and `spotify/` know nothing about ML.

## 5. Data contracts

All cross-process messages are immutable Pydantic models in `ipc/messages.py`. Field signatures (Python typing notation):

```python
class VAEstimate:
    source: Literal["face", "voice"]
    valence: float                  # [-1, +1]
    arousal: float                  # [-1, +1]
    confidence: float               # [0, 1]; 0 if no signal
    ts_capture: float               # monotonic seconds at sensor read
    ts_emit: float                  # monotonic seconds at queue post
    raw_label: str | None           # e.g. "happy" — for the why-panel
    raw_softmax: dict[str, float]   # full categorical distribution

class FusedMood:
    valence: float
    arousal: float
    confidence: float
    contributors: dict[str, float]  # weights used per modality
    smoothed_window_s: float
    ts: float

class TrackDecision:
    reason: Literal["cold_start", "sustained_shift", "track_finished",
                    "user_skip", "user_lock_release"]
    target_valence: float           # Spotify [0, 1]
    target_energy: float
    target_tempo: float | None
    seed_artists: list[str]
    seed_tracks: list[str]
    why: str                        # human-readable explanation

class TrackEvent:
    ts: float
    spotify_track_id: str
    decision: TrackDecision
    fused_mood_at_decision: FusedMood

class Heartbeat:
    pid: int
    name: str
    ts: float

ShutdownSentinel = "__SHUTDOWN__"
```

Notes:
- `source` discriminator on `VAEstimate` lets fusion treat both modalities generically.
- `raw_softmax` is carried alongside (v, a) — cheap to ship, and the why-panel uses it.
- `contributors` in `FusedMood` is the canonical record of *how much each modality mattered* for a given fused estimate. Foundation of explainability.

## 6. Perception pipelines

### 6.1 Face pipeline (`perception/face_worker.py`)

Target: 30 fps, ≤ 30 ms per frame end-to-end on CPU.

```mermaid
flowchart LR
    Cam[webcam<br/>OpenCV VideoCapture<br/>720p RGB] --> Det[MediaPipe<br/>FaceDetector]
    Det -->|bbox + landmarks| Crop[align + crop<br/>224×224]
    Crop --> HSE[HSEmotion ONNX<br/>~12 MB<br/>AffectNet 8-class<br/>+ native v/a]
    HSE --> VA["VAEstimate(source=face,<br/>v, a, conf, raw_label,<br/>raw_softmax)"]
    VA --> Q[(emotion_estimates_q)]
```

**Model choice — HSEmotion**: trained on AffectNet, returns valence + arousal natively (we skip the Russell projection for face), ONNX-runtime compatible (CPU is fine, GPU optional via DirectML / CUDA). Chosen over FER+ / DeepFace because it gives us (v, a) directly.

If no face is detected for > 1 s, the worker emits `VAEstimate(confidence=0, …)` instead of going silent — fusion needs to know the signal is absent, not stale.

### 6.2 Voice pipeline (`perception/voice_worker.py`)

Event-driven, not framerate-driven. Emits one `VAEstimate` per detected speech segment.

```mermaid
flowchart LR
    Mic[mic<br/>sounddevice<br/>16 kHz mono<br/>20 ms blocks] --> AEC[WebRTC AEC3<br/>reference =<br/>WASAPI loopback]
    AEC --> VAD[Silero VAD<br/>~4 MB ONNX]
    VAD -->|speech segments| Buf[buffer 1.5 - 3.0 s]
    Buf --> W2V[Wav2Vec2-MSP-DIM<br/>audeering / wav2vec2-large-<br/>robust-12-ft-emotion-msp-dim]
    W2V --> VA["VAEstimate(source=voice,<br/>v, a, conf, raw_label, ...)"]
    VA --> Q[(emotion_estimates_q)]
```

**AEC reference signal**: WASAPI loopback capture of the system audio output (the music we're playing) feeds the AEC reference input, so Spotify playback does not contaminate emotion features. Library: `soundcard` for cross-platform loopback capture; `webrtc-audio-processing-py` for the AEC core.

**VAD gate**: Silero VAD runs continuously and only enables Wav2Vec2 inference when speech is detected. Saves cost and avoids inferring emotion from silence or pure music.

**Model choice — Wav2Vec2-MSP-DIM**: regression head outputs valence / arousal / dominance in approximately [0, 1]. The worker linearly rescales each to the internal [-1, +1] contract (`x_internal = 2x - 1`) before constructing the `VAEstimate`. No Russell projection is needed because the output is already dimensional, not categorical.

### 6.3 Cross-cutting

- Model weights downloaded on first run via `huggingface_hub.snapshot_download` to `~/.cache/music-mood-ai/`. Not bundled in the wheel.
- ONNX Runtime auto-detects CUDA / DirectML on Windows; falls back to CPU.
- Permissions probed at launcher startup (`cv2.VideoCapture(0).isOpened()`, `sounddevice.query_devices()`); UI surfaces a clean error rather than a stack trace if either fails.

## 7. Decision pipeline

### 7.1 Fusion (`decision/fusion.py`)

Confidence-weighted late fusion with recency decay for voice (which is bursty by nature):

```python
def fuse(face_est: VAEstimate | None,
         voice_est: VAEstimate | None,
         now: float) -> FusedMood | None:
    w_face = (face_est.confidence
              if face_est is not None and (now - face_est.ts_emit) < FACE_FRESHNESS_S
              else 0.0)
    w_voice = (voice_est.confidence * math.exp(-(now - voice_est.ts_emit) / TAU_VOICE_S)
               if voice_est is not None
               else 0.0)
    if w_face + w_voice == 0.0:
        return None  # caller treats as "no signal"

    total = w_face + w_voice
    w_face, w_voice = w_face / total, w_voice / total

    v = a = 0.0
    if w_face > 0.0:
        v += w_face * face_est.valence
        a += w_face * face_est.arousal
    if w_voice > 0.0:
        v += w_voice * voice_est.valence
        a += w_voice * voice_est.arousal

    return FusedMood(
        valence=v,
        arousal=a,
        confidence=max(w_face, w_voice),
        contributors={"face": w_face, "voice": w_voice},
        smoothed_window_s=0.0,
        ts=now,
    )
```

A rolling **EMA** (window ~5 s) is then applied to produce the smoothed (v, a) trajectory consumed by the policy module. Two-stage smoothing — per-modality smoothing inside each worker, plus post-fusion EMA — kills jitter without adding visible lag.

### 7.2 Hysteresis & policy (`decision/hysteresis.py`, `decision/policy.py`)

Three-state FSM:

```mermaid
stateDiagram-v2
    [*] --> COLD_START
    COLD_START --> STABLE: 15 s elapsed → emit TrackDecision(reason=cold_start)
    STABLE --> LOCKED: user clicks lock (control_q)
    LOCKED --> STABLE: user clicks lock again (control_q)
    STABLE --> STABLE: sustained shift detected → emit TrackDecision(reason=sustained_shift)
    LOCKED --> STABLE: locked track finished → emit TrackDecision(reason=track_finished) [auto-release]
```

**Behavior:**
- `COLD_START` collects mood samples for 15 s, then emits exactly one `TrackDecision(reason="cold_start")` to start music. No track switches happen during this window.
- `STABLE` is the steady state where hysteresis-gated track switches occur.
- `LOCKED` suppresses *automatic* track switches (the user's manual skip still works); when the locked track finishes, the FSM auto-releases lock and picks the next track based on current mood.

**Track-switch trigger** (only in `STABLE`):

```
mean_va(window)         := vector mean of (v, a) over the window
rolling_stddev(window)  := L2 norm of per-axis std-devs:
                              sqrt(stddev_v(window)^2 + stddev_a(window)^2)

shift_detected =
       || mean_va(last_30s) - mean_va(last_60s) || > MAGNITUDE_THRESHOLD     (default 0.30)
   AND rolling_stddev(last_15s) < STABILITY_THRESHOLD                        (default 0.15)
   AND (now - last_track_switch_ts) > MIN_INTER_SWITCH_S                     (default 60 s)
```

These three thresholds are the most consequential tunables in the system. They live in `config.toml` and are adjusted by feel during dogfooding.

### 7.3 Recommender (`decision/recommender.py`)

When the policy emits a `TrackDecision`:

```python
target_valence = clamp((fused.valence + 1) / 2, 0, 1)   # to Spotify [0,1]
target_energy  = clamp((fused.arousal + 1) / 2, 0, 1)
target_tempo   = lerp(70, 140, target_energy)

recs = sp.recommendations(
    seed_artists=top_artists[:2],   # cached at startup from sp.current_user_top_artists
    seed_tracks=top_tracks[:1],
    target_valence=target_valence,
    target_energy=target_energy,
    target_tempo=target_tempo,
    limit=20,
)
# Filter: exclude tracks played in the last 2 hours.
# Pick: weighted-random over top 5 by inverse feature distance — never pure top-1.
```

Why **weighted-random over top 5** rather than top-1: pure top-1 picking makes the system feel deterministic and stale; the user hears the same track every time they're in the same mood. Weighted-random gives variety while keeping fit high.

The `why` string is templated from the decision context, e.g.:

> "Switched because your valence rose +0.42 and arousal +0.31 over the last 45 s. Targeting upbeat-positive (v = 0.78, e = 0.72) seeded from your top artists [Tame Impala, FKJ]. Picked Joey Pecoraro – Finding Parking (closest match, distance 0.08)."

## 8. UI

Single-window PySide6 app, dark theme, three-pane layout. Render plan:

| Widget | Reads from | Update rate |
|---|---|---|
| `WebcamView` | shared video frames + bbox overlay (read directly from face_worker via `shared_memory`) | 30 fps |
| `VAPlane` (pyqtgraph) | `fused_mood_q` | 10 fps |
| `NowPlaying` | `now_playing_q` | event-driven (push when state changes) |
| `WhyPanel` | latest `TrackDecision.why` (carried on `now_playing_q` payload) | event-driven |
| `Controls` | emits `ControlEvent(kind, ts)` to policy via `control_q` | event-driven |
| `MicLevel` | dedicated `mic_meter_q` from `voice_worker` (RMS + VAD flag) | 20 Hz |

UI runs entirely on the Qt main thread. A single `QTimer` (50 ms) drains all inbound queues (`fused_mood_q`, `now_playing_q`, `mic_meter_q`) and dispatches messages to widgets via Qt signals. `pyqtgraph.ImageItem` writes directly to a GPU texture — webcam preview at 30 fps with no frame copies.

**First-run flow:**
1. Splash screen while model weights download (progress bar).
2. Spotify OAuth: `localhost` redirect, capture access + refresh tokens, persist via `keyring` in OS keychain.
3. Webcam + mic permission probes; clean error UI on failure.
4. Main window.

**Theme:** Qt `Fusion` style + custom dark `QPalette` + Inter / JetBrains Mono fonts shipped with the app.

## 9. Persistence & privacy

### 9.1 What we store (SQLite via SQLModel)

Single DB file at `%LOCALAPPDATA%\music-mood-ai\data.db` (Windows) / `~/.local/share/music-mood-ai/data.db` (Linux/macOS).

| Table | Purpose | Retention |
|---|---|---|
| `session` | one row per app launch (start, end, machine, version) | forever |
| `mood_sample` | downsampled `FusedMood` at 1 Hz | 30-day rolling window |
| `track_event` | every play/skip/lock + `TrackDecision` + `why` string | forever |
| OAuth tokens | **NOT in DB** — stored via `keyring` in OS keychain | refresh-token lifetime |

### 9.2 What we deliberately do NOT store

- No raw video frames (discarded after inference).
- No raw audio (discarded after inference).
- No softmax/logits beyond the per-track-decision snapshot.

### 9.3 User-facing privacy controls (Settings → Privacy)

- ⏸ **Pause detection**: kills face + voice workers, UI shows clear paused state, mic + webcam are released.
- 🗑 **Clear today's session**: deletes mood samples + track events for the current session.
- 🔥 **Erase all history**: drops + recreates the DB file.
- 📤 **Export my data**: dumps the DB to JSON for portability.

These controls are also documented in the README.

## 10. Testing strategy

Coverage target **80 %** on `decision/`, `perception/russell_grid.py`, `ipc/messages.py`. TDD on all of `decision/`.

### 10.1 Unit tests

- `fusion.fuse()` — table-driven, 12 scenarios (both modalities present, one stale, one missing, recency-decay edges, zero-confidence guards).
- `russell_grid.project()` — every categorical label round-trips to a known (v, a) within ± tolerance.
- `hysteresis` FSM — property-based via `hypothesis`: any input sequence leaves the FSM in a valid state, no double-switches inside cooldown.
- `recommender.build_decision()` — verifies correct Spotify target features and a non-empty `why` string for representative `FusedMood` inputs.
- `policy.evaluate()` — the trigger condition tested across synthetic mood trajectories (linear shift, oscillation, step, slow drift).

### 10.2 Integration tests

- `face_worker` end-to-end on a fixture video file (3 s, one face cycling through 4 emotions) — asserts ≥ 3 distinct `VAEstimate`s with reasonable v/a values.
- `voice_worker` end-to-end on RAVDESS audio fixtures — asserts emotion correctly identified above chance.
- `spotify_controller` against `spotipy` mocked with `responses` — verifies retry on 429, token refresh, device-not-found fallback.

### 10.3 Manual / dogfood checklist

- 10-minute session: no UI stutter; ≤ 6 track switches; lock and pause respected.
- Spotify offline: clear error UI, no crash.
- Webcam unplugged mid-session: face_worker exits cleanly, fusion falls back to voice-only.

### 10.4 CI

`uv run pytest --cov` on every push (GitHub Actions). Model weights mocked or skipped in CI to keep runtime fast.

## 11. Phasing & scope

### v1 (MVP — ~10–14 working days for one person)

- Multi-process supervisor + IPC plumbing.
- Face pipeline (MediaPipe + HSEmotion).
- Voice pipeline (sounddevice + WebRTC AEC + Silero VAD + Wav2Vec2-MSP-DIM).
- Confidence-weighted fusion + EMA smoothing.
- Hysteresis policy + cold-start + lock + skip.
- Spotify OAuth + Recommendations API + active-device playback.
- PySide6 UI: webcam view, v/a plane, now-playing, why-panel, controls, mic level.
- SQLite persistence with privacy controls.
- First-run setup (model download, Spotify auth, permission probes).
- Tests at ≥ 80 % coverage on `decision/`.
- Windows build via PyInstaller.

### v2 (deferred)

- Mood-history timeline view (daily/weekly graph with track-event overlay).
- Personal preference learning: a small per-user model on top of `track_event` history that biases recommendations toward tracks the user did *not* skip in similar moods.
- Local music library fallback when Spotify is offline (Approach D from Q2).
- Phone companion app showing real-time mood.
- Multi-user / face-recognition profile switching.

### Out of scope

- Cloud inference, account systems, web hosting.
- Detecting non-affective states (drowsiness, stress for clinical use).
- Therapy / wellness claims of any kind.

## 12. Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| WASAPI loopback for AEC reference is finicky on some Windows configs | Medium | Fallback path: if loopback unavailable, voice worker auto-disables when system audio RMS exceeds a threshold, so we don't infer mood from playback bleed. |
| Wav2Vec2 inference latency exceeds 1 s on weaker CPUs | Low–Medium | Switch to ONNX-quantized variant; documented as a config flag. |
| First-run model download (~700 MB) feels heavy | Medium | Honest progress UI; resumable downloads via `huggingface_hub` cache; documented in README. |
| Spotify rate limits during dev (track-switch storms) | Medium | Cooldown enforced by policy; local response cache via `httpx` + `hishel`. |
| HSEmotion accuracy degrades on non-frontal faces | Low | MediaPipe head-pose check; if yaw or pitch > 30°, downweight face confidence in fusion. |
| Privacy claims invalidated by an inadvertent log of frames/audio | High impact, low likelihood | Explicit unit test asserts no `np.ndarray` of shape (H, W, 3) and no audio buffer is ever passed to `loguru.logger`. |

## 13. Decision log

Choices made during brainstorming, recorded so future readers see the *why*:

| Decision | Choice | Reason |
|---|---|---|
| Deployment profile | Local Python desktop | Privacy-first; unlocks PyTorch/ONNX ecosystem. |
| Music source | Spotify (Premium) | Recommendations API + valence/energy features map directly onto Russell's circumplex. |
| Modality strategy | Full multimodal fusion from day 1 | Portfolio target; fusion is the interesting engineering. |
| Mood representation | Hybrid: continuous (v,a) internally, categorical labels for UI | Clean fusion math + intuitive display, single source of truth. |
| UI framework | PySide6 + pyqtgraph | Real-time multimedia + native desktop polish + LGPL. |
| Autonomy level | Auto-DJ with smart guardrails (hysteresis, lock, why-panel) | Best balance of "magic" and respect for user agency. |
| Process topology | Multi-process with explicit IPC | Sidesteps GIL contention; production-grade isolation. |

## 14. Open questions (for v1 implementation phase)

- Exact threshold values for hysteresis (`MAGNITUDE_THRESHOLD`, `STABILITY_THRESHOLD`, `MIN_INTER_SWITCH_S`) — to be tuned during dogfooding.
- Whether to ship `keyring` backend explicitly on Windows (`keyring.backends.Windows`) or rely on auto-detection.
- ONNX execution provider preference order on Windows: CUDA > DirectML > CPU vs. DirectML > CUDA > CPU.

---

**Next step:** user reviews this spec, then we transition to the implementation plan via the `superpowers:writing-plans` skill.
