# Music-Mood-AI

Local Python desktop app that detects your emotion in real time from webcam + microphone and DJs Spotify tracks that match your mood.

---

## ✅ First-run checklist (do these once, in order)

The codebase is built and committed. These are the live steps that need a human (and your Spotify account) to complete before the app will run end-to-end. Tick them off as you go.

### 1. Spotify developer app

- [ ] Go to https://developer.spotify.com/dashboard and log in with your Spotify Premium account.
- [ ] Click **Create app**. Name it whatever you want (e.g. `music-mood-ai-local`).
- [ ] In **Redirect URIs**, add **exactly**: `http://localhost:8765/callback`
- [ ] Save the app.
- [ ] On the app page, copy the **Client ID** and **Client Secret** (click "View client secret").

### 2. Local credentials file

- [ ] In the project root, copy `.env.example` to `.env`:
  ```bash
  cp .env.example .env
  ```
- [ ] Open `.env` and paste in your `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
- [ ] Leave `SPOTIFY_REDIRECT_URI=http://localhost:8765/callback` as-is (must match the Spotify dashboard).

### 3. Install Python dependencies

- [ ] From the project root:
  ```bash
  uv sync
  ```
- [ ] On Windows, if `mediapipe` or `webrtc-audio-processing-py` fail to install, see **Troubleshooting** below — both have graceful fallbacks built in.

### 4. Active Spotify Connect device

- [ ] Open the **Spotify desktop app** (or the web player) and start playing **any track once**, then pause it. This registers your machine as an active Connect device — without one, programmatic playback fails with `NoActiveDeviceError`.

### 5. First launch

- [ ] Run the app:
  ```bash
  uv run python -m music_mood_ai
  ```
- [ ] A first-run splash screen will download **~700 MB** of model weights (HSEmotion + Wav2Vec2-MSP-DIM + Silero VAD) into `~/.cache/music-mood-ai/`. Plan ~5–15 min depending on connection.
- [ ] A browser window will open for Spotify OAuth — approve the requested scopes. The token is stored in your OS keychain (not on disk).
- [ ] Grant webcam + microphone permission if your OS prompts.

### 6. Dogfood

- [ ] Use the app for 10 minutes. The UI should stay smooth; tracks should switch ~every 1–3 minutes when your mood drifts; **Lock** prevents auto-switching; **Skip** switches now; **Pause detection** releases camera + mic.
- [ ] Check **Settings → Privacy** to confirm clear-session and erase-all work.

### 7. Tag the v1 release (optional but satisfying)

- [ ] After a clean dogfood session:
  ```bash
  git tag -a v0.1.0 -m "music-mood-ai v0.1 — production-ready MVP"
  ```

### 8. Build a portable Windows `.exe` (optional)

- [ ] After everything above works:
  ```bash
  uv run pyinstaller packaging/music_mood_ai.spec
  ./dist/music-mood-ai/music-mood-ai.exe
  ```
- [ ] Model weights are not bundled — the `.exe` will reuse the same `~/.cache/music-mood-ai/` from your dev install on first run.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv sync` fails on `mediapipe` | Try `uv add "mediapipe==0.10.21"`. If it still won't install on Python 3.13, install separately into the venv: `uv pip install --no-deps "mediapipe<0.11"`. The face worker requires it. |
| `uv sync` fails on `webrtc-audio-processing-py` | Optional. The voice worker auto-disables AEC and falls back to a system-RMS gate (the loopback ref is captured by `soundcard`, which is required). |
| `NoActiveDeviceError` on first play | You skipped step 4. Open Spotify, play any track once, retry. |
| OAuth browser doesn't redirect | Confirm `http://localhost:8765/callback` is in **both** the Spotify dashboard and `.env` exactly. |
| First-run download stalls | Cancel and rerun — `huggingface_hub` resumes from cache. |
| UI stutters | Check Task Manager: face/voice worker should each use 1 CPU core. If GPU is available, ONNX Runtime will auto-pick CUDA / DirectML. |
| Mic emotion classified as music lyrics | AEC may not be active. Verify `pyproject.toml` installed `webrtc-audio-processing-py`; otherwise expect lower voice quality during loud playback. |
| Webcam shows but no face detected | MediaPipe needs reasonable lighting + frontal pose. Yaw/pitch beyond ±30° degrades detection. |

---

## Privacy

- All inference is **local**. No audio or video data leaves your device.
- Spotify is contacted only for playback control + recommendation queries.
- Mood samples and track events are stored in a local SQLite DB at:
  - Windows: `%LOCALAPPDATA%\music-mood-ai\data.db`
  - macOS: `~/Library/Application Support/music-mood-ai/data.db`
  - Linux: `~/.local/share/music-mood-ai/data.db`
- Manage from **Settings → Privacy**: Clear today's session · Erase ALL history · Export to JSON.
- OAuth tokens live in your OS keychain via `keyring`, never in the DB or on disk in plaintext.

---

## How it works

1. **Five processes**, supervised by a launcher with heartbeats + respawn:
   - `face_worker` — webcam → MediaPipe → HSEmotion → `(valence, arousal)` at ~30 fps
   - `voice_worker` — mic → WebRTC AEC (loopback ref via `soundcard`) → RMS-VAD → Wav2Vec2-MSP-DIM regression head, emits one estimate per detected speech segment
   - `decision_worker` — confidence-weighted late fusion + EMA smoother + 3-state hysteresis FSM (`COLD_START → STABLE ↔ LOCKED`)
   - `spotify_worker` — Spotify Recommendations API + Connect device control + 429 retry
   - Qt UI — main thread, drains queues via 50 ms `QTimer`, renders via `pyqtgraph`
2. **IPC**: `multiprocessing.Queue` per logical channel; video frames via `multiprocessing.shared_memory` ring buffer (zero-copy at 30 fps).
3. **Mood representation**: continuous valence × arousal internally (Russell's circumplex), categorical labels derived for display.
4. **Track switch trigger**: `mean_va(last 30s) − mean_va(last 60s)| > 0.30` AND `rolling_stddev(last 15s) < 0.15` AND `60s` since last switch.
5. **The "why" panel**: every `TrackDecision` carries a human-readable reason string ("Switched because your valence rose +0.42 ..."), which rides on the `now_playing_q` payload to the UI.

Full design: `docs/superpowers/specs/2026-04-28-music-mood-ai-design.md`
Implementation plan: `docs/superpowers/plans/2026-04-28-music-mood-ai.md`
What was actually built: `docs/superpowers/EXECUTION_REPORT.md`

---

## Tests

```bash
uv run pytest                          # unit + non-slow integration (79 tests)
uv run pytest -m slow                  # includes model-weight smoke tests (require network)
uv run ruff check src tests
uv run mypy src
```

CI runs the same gauntlet on every push (`.github/workflows/ci.yml`).

---

## Manual smoke scripts (after step 5 above succeeds)

Two end-to-end scripts that exercise the perception and Spotify halves without the full UI:

```bash
uv run python scripts/smoke_perception.py   # 20 s of face + voice estimates → stdout
uv run python scripts/smoke_spotify.py      # OAuth + recommendation request + chosen track
```

---

## Status

- **v0.1-m1** (2026-04-28) — Foundation + decision pipeline, ≥80% coverage on pure-logic modules
- **v0.1-m2** (2026-04-29) — Perception + persistence + Spotify integration committed
- **v0.1.0** — *deferred until you complete the first-run checklist above*

v2 (deferred): mood-history timeline, personal preference learning, local-library fallback, phone companion, multi-user profiles. See spec §11.

---

## License

MIT.
