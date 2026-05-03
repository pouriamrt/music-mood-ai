# Music-Mood-AI

Local Python desktop app that detects your emotion in real time from webcam + microphone and DJs Spotify tracks that match your mood.

---

## ✅ First-run checklist (do these once, in order)

The codebase is built and committed. These are the live steps that need a human (and your Spotify account) to complete before the app will run end-to-end. Tick them off as you go.

### 1. Spotify developer app

- [ ] Go to https://developer.spotify.com/dashboard and log in with your Spotify Premium account.
- [ ] Click **Create app**. Name it whatever you want (e.g. `music-mood-ai-local`).
- [ ] In **Redirect URIs**, add **exactly**: `https://127.0.0.1:8765/callback`
  - Spotify requires HTTPS as of April 2025, **and** the runtime authorize endpoint rejects the hostname `localhost` (only the loopback IP `127.0.0.1` is accepted) — this is stricter than the dashboard's input validation. The app generates a self-signed cert at `~/.cache/music-mood-ai/cert/` covering `127.0.0.1` so the local callback server can speak TLS. Your browser will show a one-time "this site is not secure" warning during first-time auth — clicking through is safe; the connection is loopback-only.
- [ ] Save the app.
- [ ] On the app page, copy the **Client ID** and **Client Secret** (click "View client secret").

### 2. Local credentials file

- [ ] In the project root, copy `.env.example` to `.env`:
  ```bash
  cp .env.example .env
  ```
- [ ] Open `.env` and paste in your `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
- [ ] Leave `SPOTIFY_REDIRECT_URI=https://127.0.0.1:8765/callback` as-is (must match the Spotify dashboard exactly — note: `127.0.0.1`, not `localhost`).

### 3. Install Python dependencies

- [ ] From the project root:
  ```bash
  uv sync
  ```
- [ ] On Windows, if `webrtc-audio-processing-py` fails to install, see **Troubleshooting** below — there's a graceful fallback built in.

### 4. Active Spotify Connect device

- [ ] Open the **Spotify desktop app** (or the web player) and start playing **any track once**, then pause it. This registers your machine as an active Connect device — without one, programmatic playback fails with `NoActiveDeviceError`.

### 5. First launch

- [ ] Run the app:
  ```bash
  uv run python -m music_mood_ai
  ```
- [ ] A first-run splash screen will download **~700 MB** of model weights into `~/.cache/music-mood-ai/`. Plan ~5–15 min depending on connection.
  - YuNet ONNX face detector (~230 KB) — pulled from `opencv/opencv_zoo`. Replaces Mediapipe (which has no working Python 3.13 wheel — the `mp.solutions` namespace was dropped and the Tasks API ships incomplete on Windows for cp313).
  - HSEmotion ONNX (~16 MB) — pulled directly from the upstream `sb-ai-lab/EmotiEffLib` GitHub repo (not HuggingFace; the model has no HF mirror).
  - Wav2Vec2-MSP-DIM (~700 MB) + Silero VAD — pulled from HuggingFace.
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
| Face detection silently does nothing | The bundled YuNet model needs OpenCV 4.7+ — confirm with `python -c "import cv2; print(cv2.__version__)"`. Older OpenCV won't have `cv2.FaceDetectorYN_create`. |
| `uv sync` fails on `webrtc-audio-processing-py` | Optional. The voice worker auto-disables AEC and falls back to a system-RMS gate (the loopback ref is captured by `soundcard`, which is required). |
| `NoActiveDeviceError` on first play | You skipped step 4. Open Spotify, play any track once, retry. |
| OAuth browser doesn't redirect | Confirm `https://127.0.0.1:8765/callback` is in **both** the Spotify dashboard and `.env` exactly. If you see a "not secure" cert warning, click "Advanced" → "Proceed" — the cert is the app's local self-signed one. |
| OAuth fails with `redirect_uri: Insecure` | The dashboard URI is registered as `https://localhost:...` (or any hostname). Spotify's runtime rejects `localhost` even with HTTPS; only the loopback IP `127.0.0.1` works. Update the dashboard URI to `https://127.0.0.1:8765/callback`. |
| OAuth fails with `Port 8765 is already in use` | Another process owns the port. Find and stop it (Windows: `netstat -ano \| findstr :8765`); the port must match the registered redirect URI exactly, so we don't auto-fallback. |
| Want a fresh OAuth cert | Delete `~/.cache/music-mood-ai/cert/` — a new self-signed cert is generated on next auth. |
| First-run download stalls | Cancel and rerun — `huggingface_hub` resumes from cache. |
| UI stutters | Check Task Manager: face/voice worker should each use 1 CPU core. If GPU is available, ONNX Runtime will auto-pick CUDA / DirectML. |
| Mic emotion classified as music lyrics | AEC may not be active. Verify `pyproject.toml` installed `webrtc-audio-processing-py`; otherwise expect lower voice quality during loud playback. |
| Webcam shows but no face detected | YuNet needs reasonable lighting + frontal pose. Yaw/pitch beyond ±45° degrades detection. Lower the threshold by editing `YUNET_SCORE_THRESHOLD` in `face_detector.py`. |
| Webcam preview is frozen but emotion text keeps updating | Your camera ignored `cv2.CAP_PROP_FRAME_WIDTH/HEIGHT` (a known DSHOW quirk on Windows) and returned a smaller native frame. `face_worker` now resizes defensively and logs `camera returned WxH (requested ...) — resizing every frame` on first detection. If the warning fires every run, set `[face].frame_width / frame_height` in `config.toml` to match your camera's native size to avoid the per-frame resize cost. |
| Picked songs don't match your mood | Two likely causes. (1) Your library has many tracks whose artists carry no Spotify genre tags or tags missing from `decision/genre_mood.GENRE_MOOD` — startup logs `library pool built (N tracks, K mood-known, M unknown)`; if `K` is small, add tags to the dictionary. (2) The genre coordinates themselves disagree with your taste — every pick logs `controller: target=(+v,+a) top=[(dist, name, mood_v, mood_a), ...]` so you can see exactly which (v, a) the chosen track was scored at and adjust the dictionary. |
| Music switches every second / loops on skip | Should be fixed in v0.1-m2+. The `spotify_worker` runs a 6 s post-play grace window so Spotify's now-playing API has time to reflect our `play_uri` call. If it recurs, check `spotify_worker: previous track ended (autoplay=..., stopped=...) — picking next` log frequency. |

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
   - `face_worker` — webcam → YuNet → HSEmotion → `(valence, arousal)` at ~30 fps
   - `voice_worker` — mic → WebRTC AEC (loopback ref via `soundcard`) → RMS-VAD → Wav2Vec2-MSP-DIM regression head, emits one estimate per detected speech segment
   - `decision_worker` — confidence-weighted late fusion + EMA smoother + 3-state hysteresis FSM (`COLD_START → STABLE ↔ LOCKED`)
   - `spotify_worker` — local genre→mood ranker over the user's saved + top tracks (the `/v1/recommendations` and `/v1/audio-features` endpoints were deprecated for new apps on 2024-11-27, so we can't query Spotify for mood-matched tracks anymore) + Connect device control + 429 retry
   - Qt UI — main thread, drains queues via 50 ms `QTimer`, renders with native Qt (`QLabel`/`QPainter`); pyqtgraph is configured but not used for live widgets after a Windows segfault was traced to its event-loop interactions.
2. **IPC**: `multiprocessing.Queue` per logical channel; video frames via `multiprocessing.shared_memory` ring buffer (zero-copy at 30 fps).
3. **Mood representation**: continuous valence × arousal internally (Russell's circumplex), categorical labels derived for display.
4. **Recommender pipeline**: at startup, `spotify_worker` pulls the user's top tracks (medium + short term) plus saved tracks, batch-fetches each unique artist's Spotify genre tags, and pre-scores every track to `(v, a)` by averaging the matched-genre vectors from `decision/genre_mood.GENRE_MOOD`. The picker ranks by L2 distance from the target mood and weighted-randomly samples from the top N for variety. Tracks with **no** matched genres are excluded from the candidate pool by default — folding them in at `(0, 0)` would make them dominate any near-neutral target.
5. **Track switch trigger**: `|mean_va(last 30s) − mean_va(last 60s)| > magnitude_threshold` AND `rolling_stddev(last 15s) < stability_threshold` AND `min_inter_switch_s` since last switch. Defaults live in `config.toml` under `[policy]`.
6. **Track-end detection**: `spotify_worker` polls `current_playback` once per second; when Spotify advances to a track we didn't pick (autoplay) or playback stops, an internal `ControlEvent(kind="skip")` is enqueued so the next mood-driven pick fires immediately. A 6 s grace window after every `play_uri` prevents an infinite skip loop while the API catches up.
7. **The "why" panel**: every `TrackDecision` carries a human-readable reason string ("Switched because your valence rose +0.42 ..."), which rides on the `now_playing_q` payload to the UI.

Full design: `docs/superpowers/specs/2026-04-28-music-mood-ai-design.md`
Implementation plan: `docs/superpowers/plans/2026-04-28-music-mood-ai.md`
What was actually built: `docs/superpowers/EXECUTION_REPORT.md`

---

## Tests

```bash
uv run pytest                          # unit + non-slow integration (135 tests)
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
