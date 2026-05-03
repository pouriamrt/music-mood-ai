# music-mood-ai

> **Local desktop app that watches your face, listens to your voice, infers your mood in real time, and auto-DJs Spotify to match it.**

100% local inference. No mood data ever leaves your machine. Spotify is contacted only for playback control.

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20mypy%20%2B%20pytest-success.svg)](.github/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-135%20passing-brightgreen.svg)](#tests)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](#)

---

## What it does

Five subsystems running concurrently — supervised by a launcher with bounded respawn — fuse webcam emotion + voice emotion into a continuous **(valence, arousal)** mood vector, smooth it, and pick Spotify tracks from your library that match. No prompts, no sliders. Just sit down, open the app, and it works.

```mermaid
flowchart LR
    Face[<b>Face</b><br/>cv2 + YuNet<br/>+ HSEmotion<br/><i>~30 fps</i>]
    Voice[<b>Voice</b><br/>Silero VAD<br/>+ Wav2Vec2<br/><i>per speech segment</i>]
    Fusion[<b>Fusion</b><br/>confidence-weighted<br/>+ recency decay<br/>+ EMA smooth]
    Policy[<b>Policy</b><br/>3-gate hysteresis<br/>+ cooldown<br/>+ state FSM]
    Picker[<b>Recommender</b><br/>L2 distance over<br/>local mood-scored<br/>library pool]
    Spotify[<b>Spotify</b><br/>Connect device<br/>+ track-end<br/>detection]

    Face -->|VAEstimate| Fusion
    Voice -->|VAEstimate| Fusion
    Fusion -->|FusedMood| Policy
    Policy -->|TrackDecision| Picker
    Picker -->|URI| Spotify
    Spotify -.NowPlaying.-> UI((Qt UI<br/>VA plane<br/>+ webcam<br/>+ now-playing))

    classDef perception fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    classDef logic fill:#f3e5f5,stroke:#7b1fa2,color:#4a148c
    classDef external fill:#fff3e0,stroke:#f57c00,color:#e65100
    classDef ui fill:#e8f5e9,stroke:#388e3c,color:#1b5e20
    class Face,Voice perception
    class Fusion,Policy,Picker logic
    class Spotify external
    class UI ui
```

---

## Highlights

- **Real-time multimodal emotion fusion** — face (HSEmotion via ONNX) + voice (Wav2Vec2 + Silero VAD), confidence-weighted with recency decay
- **Fully local inference** — no audio, video, or mood data ever leaves your device
- **Post-deprecation Spotify recommender** — `/v1/recommendations` and `/v1/audio-features` were killed for new apps in Nov 2024; we replace them with a local genre→mood mapping over your saved + top tracks
- **Three-gate hysteresis** — track only switches when mood shift is sustained, stable, and outside cooldown — no flip-flopping on micro-expressions
- **Speaker-bleed mitigation** — Silero VAD distinguishes speech from music, plus a music-active IPC gate so the app's own playback can never drive a mood update
- **Process isolation + supervised respawn** — five processes (camera, mic, decision, Spotify, Qt UI) supervised with heartbeats and bounded retry
- **Native Qt rendering** — no pyqtgraph, no `QNetworkAccessManager`, no segfault traps on Windows
- **HTTPS OAuth with self-signed cert** — Spotify rejects `localhost` callbacks for new apps; we run TLS at `https://127.0.0.1:8765`

---

## Architecture

Five processes, supervised by a launcher in the parent. IPC via `multiprocessing.Queue` for messages and a `multiprocessing.shared_memory` ring buffer for zero-copy webcam frames at 30 fps.

```mermaid
graph TB
    subgraph Parent["Parent process (Qt UI)"]
        UI[MainWindow<br/>QTimer 50ms drain]
        Launcher[Launcher<br/>heartbeat supervisor<br/>bounded respawn]
        DB[(SQLite<br/>session log)]
    end

    subgraph Workers["Spawned worker processes"]
        FW[face_worker<br/>cv2 + ONNX]
        VW[voice_worker<br/>sounddevice + ONNX]
        DW[decision_worker<br/>fuse + smooth + policy]
        SW[spotify_worker<br/>spotipy + HTTPS auth]
    end

    subgraph IPC["IPC primitives"]
        MQ[multiprocessing.Queue<br/>per channel]
        SM[shared_memory<br/>frame ring]
        MA[Value c_bool<br/>music_active]
    end

    Launcher -.spawn + heartbeat.-> FW
    Launcher -.spawn + heartbeat.-> VW
    Launcher -.spawn + heartbeat.-> DW
    Launcher -.spawn + heartbeat.-> SW

    FW -->|VAEstimate| MQ
    VW -->|VAEstimate| MQ
    MQ --> DW
    DW -->|FusedMood<br/>TrackDecision| MQ
    MQ --> SW
    SW -->|NowPlaying| MQ
    MQ --> UI

    FW -->|RGB frame| SM
    SM --> UI

    SW -->|is_playing| MA
    MA --> VW

    DW --> DB
    SW --> DB

    classDef worker fill:#e3f2fd,stroke:#1976d2
    classDef ui fill:#e8f5e9,stroke:#388e3c
    classDef ipc fill:#fff3e0,stroke:#f57c00
    classDef store fill:#fce4ec,stroke:#c2185b
    class FW,VW,DW,SW worker
    class UI,Launcher ui
    class MQ,SM,MA ipc
    class DB store
```

### Why processes, not threads
- `cv2.VideoCapture.read()` blocks the OS thread — sharing with Qt would freeze the UI
- ONNX `Run()` holds the GIL — threads would serialize ML inference
- A worker crash (camera unplugged, network glitch) shouldn't take down the UI

### Why `spawn`, not `fork`
- Windows only has `spawn`
- `fork` on POSIX would inherit Qt + cv2 state that doesn't survive duplication

---

## How a song change happens

```mermaid
stateDiagram-v2
    [*] --> COLD_START
    COLD_START --> STABLE: cold_start_s elapsed → first pick
    STABLE --> STABLE: sustained_shift fires
    STABLE --> LOCKED: user clicks Lock
    LOCKED --> STABLE: user_lock_release<br/>or track ends naturally
    STABLE --> STABLE: user_skip<br/>(bypasses cooldown)
    STABLE --> STABLE: track_finished
    LOCKED --> LOCKED: user_skip allowed
```

**Five trigger reasons** for a new pick:

| Reason | Bypasses cooldown? | Bypasses LOCKED? |
|---|---|---|
| `cold_start` | Yes (initial) | N/A |
| `sustained_shift` | No | **No** |
| `user_skip` | **Yes** | **Yes** |
| `user_lock_release` | Yes | (transitions out) |
| `track_finished` | Yes | (releases lock first) |

**The `sustained_shift` triple-gate** — only fires when ALL of these clear:
1. **Magnitude** — `‖mid_window_mean − long_window_mean‖ ≥ 0.20`
2. **Stability** — `stddev(short_window) < 0.25` (mood is held, not jittery)
3. **Cooldown** — `≥ 20s since last switch`

A diagnostic log line every 5 seconds tells you exactly which gate is blocking:
```
decision_worker: state=STABLE samples=12/30/60 (short/mid/long)
mag=0.085/0.20 stddev=0.142/0.25 cooldown=15s fires=0
```

---

## Quickstart

### 1 · Spotify Developer App

1. Go to <https://developer.spotify.com/dashboard> and log in (Spotify Premium required for playback control).
2. **Create app** → name it whatever (e.g. `music-mood-ai-local`).
3. Under **Redirect URIs**, add **exactly**: `https://127.0.0.1:8765/callback`
   > Spotify rejects `localhost` for new apps even with HTTPS — only the loopback IP `127.0.0.1` works at runtime. The app generates a self-signed cert for `127.0.0.1` so the local callback can speak TLS.
4. Save and copy the **Client ID** and **Client Secret**.

### 2 · Local credentials

```bash
cp .env.example .env
# edit .env and paste in SPOTIFY_CLIENT_ID + SPOTIFY_CLIENT_SECRET
# leave SPOTIFY_REDIRECT_URI as-is
```

### 3 · Install dependencies

```bash
uv sync
```

### 4 · Active Spotify Connect device

Open the **Spotify desktop app** (or the web player) and start any track once. This registers your machine as an active Connect target — without one, programmatic playback fails with `NoActiveDeviceError`.

### 5 · Launch

```bash
uv run python -m music_mood_ai
```

The first run downloads ~700 MB of model weights into `~/.cache/music-mood-ai/` (one-time). A browser window opens for Spotify OAuth — approve the requested scopes. The token is stored in your OS keychain via `keyring`, never on disk.

---

## Configuration

All knobs live in `config.toml`. The most useful:

```toml
[policy]
cold_start_s         = 10.0   # delay before first pick
magnitude_threshold  = 0.20   # lower = more sensitive to mood shifts
stability_threshold  = 0.25   # higher = tolerates jittery readings
min_inter_switch_s   = 20.0   # cooldown — lower = switches faster

[fusion]
ema_window_s = 5.0            # mood smoothing — lower = more responsive

[voice]
vad_threshold    = 0.5         # Silero speech-prob threshold (0.5 is recommended)
aec_enabled      = true        # acoustic echo cancellation
assume_headphones = false      # true = skip loopback/AEC (no speaker bleed)

[face]
camera_index   = 0
frame_width    = 1280
frame_height   = 720
```

Set `assume_headphones = true` if you wear headphones — disables loopback + AEC (both unnecessary when no speaker bleed is possible).

---

## Tech stack

| Layer | Tech |
|---|---|
| GUI | PySide6 (raw Qt — no pyqtgraph) |
| Face detection | YuNet via OpenCV 4.7+ (replaced mediapipe — broken on Python 3.13) |
| Face emotion | HSEmotion `enet_b0_8_va_mtl` ONNX, projected to Russell circumplex |
| Voice detection | Silero VAD via torch.hub |
| Voice emotion | Wav2Vec2-MSP-DIM ONNX |
| Echo cancel | WASAPI loopback (`soundcard`) + `webrtc-audio-processing` |
| Spotify | `spotipy` + custom HTTPS OAuth flow (self-signed cert via `cryptography`) |
| HTTP | `httpx` (Qt-incompatible OpenSSL on Windows ruled out `QNetworkAccessManager`) |
| Persistence | SQLite via SQLAlchemy |
| Process supervision | `multiprocessing` with bounded respawn + heartbeat health |
| Packaging | `uv` for deps, `PyInstaller` for `.exe` |
| Tests | `pytest` (135 passing) |
| Lint / type | `ruff`, `mypy` |

---

## Privacy

- **All inference is local.** No audio or video data ever leaves your device.
- Spotify is contacted **only** for playback control + track metadata.
- Mood samples and track events are stored in a local SQLite DB at:
  - **Windows:** `%LOCALAPPDATA%\music-mood-ai\data.db`
  - **macOS:** `~/Library/Application Support/music-mood-ai/data.db`
  - **Linux:** `~/.local/share/music-mood-ai/data.db`
- OAuth tokens live in your OS keychain via `keyring` — never in the DB or on disk in plaintext.
- **Settings → Privacy** lets you clear today's session, erase all history, or export to JSON.

---

## Tests

```bash
uv run pytest                          # unit + non-slow integration (135 tests, ~22s)
uv run pytest -m slow                  # includes model-weight smoke tests (require network)
uv run ruff check src tests            # lint
uv run mypy src                        # types
```

CI runs the same gauntlet on every push (`.github/workflows/ci.yml`).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `NoActiveDeviceError` on first play | Open Spotify, play any track once, then retry. |
| OAuth fails with `redirect_uri: Insecure` | The dashboard URI must be `https://127.0.0.1:8765/callback` — `localhost` is rejected even with HTTPS. |
| OAuth fails with `Port 8765 is already in use` | Another process owns the port. Find and stop it (Windows: `netstat -ano \| findstr :8765`). |
| Want a fresh OAuth cert | Delete `~/.cache/music-mood-ai/cert/` — a new cert is generated on next auth. |
| Webcam preview frozen but emotion text updates | Camera ignored `CAP_PROP_FRAME_WIDTH/HEIGHT` (DSHOW quirk). The worker resizes defensively; set `[face].frame_width/height` in `config.toml` to your camera's native size to skip the resize cost. |
| Webcam shows but no face detected | YuNet needs reasonable lighting + frontal pose (yaw/pitch within ±45°). |
| Picked songs don't match your mood | Check startup log for `library pool built (N tracks, K mood-known, M unknown)`. If `K` is small, your library has many tracks with no recognized genre tags — extend `decision/genre_mood.GENRE_MOOD`. |
| Music switches every second / loops on skip | Should not occur in current versions — there's a 6 s post-`play_uri` grace window. If it recurs, check `spotify_worker: previous track ended ...` log frequency. |
| Mic emotion classified as music lyrics | The Silero VAD + music-active gate should prevent this. If `assume_headphones=true` you've disabled the safety; turn it off if you use speakers. |

See [`packaging/`](packaging/) for the PyInstaller spec to build a portable Windows `.exe`.

---

## Status

- **v0.1.0** — Production-ready MVP: full perception → fusion → policy → Spotify pipeline, 135 tests passing, CI green
- **Hardening passes** — Two cloud-review iterations covering supervisor robustness, AFK control event handling, autoplay vs. external user action distinction, and post-deprecation Spotify recommender
- **Speaker-bleed mitigation** — Three-layer defense (Silero VAD + music-active IPC gate + headphones config)
- **Roadmap** — Mood history timeline, personal preference learning, local-library fallback, phone companion, multi-user profiles

---

## License

MIT — see [LICENSE](LICENSE).

---

## Acknowledgments

- [HSEmotion](https://github.com/sb-ai-lab/EmotiEffLib) — face emotion model (Andrey V. Savchenko et al.)
- [Silero VAD](https://github.com/snakers4/silero-vad) — speech detection
- [Wav2Vec2-MSP-DIM](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) — voice emotion regression
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) — face detection
- [Russell circumplex](https://en.wikipedia.org/wiki/Emotion_classification#Circumplex_model) — Russell, J.A. (1980)
