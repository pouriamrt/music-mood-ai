# Music-Mood-AI

Local Python desktop app that detects your emotion in real time from webcam + microphone and DJs Spotify tracks that match your mood.

## Privacy

- All inference is **local**. No audio or video data leaves your device.
- Spotify is only contacted for playback control + recommendation queries.
- Mood samples and track events are stored in a local SQLite DB; you can clear them at any time from **Settings → Privacy**.

## Requirements

- Python 3.13+
- [`uv`](https://github.com/astral-sh/uv) for dependency management
- Webcam (any)
- Microphone (any)
- **Spotify Premium** (free accounts cannot be controlled programmatically)
- An active Spotify Connect device (the desktop client running on your machine works fine)

## Setup

1. Clone the repo and install dependencies:
   ```bash
   uv sync
   ```
2. Create a Spotify app at https://developer.spotify.com/dashboard, copy `Client ID` + `Client Secret` into a `.env` file in the project root (use `.env.example` as a template). Set the redirect URI to `http://localhost:8765/callback` in both the dashboard and `.env`.
3. The first run downloads ~700 MB of model weights (HSEmotion + Wav2Vec2-MSP-DIM + Silero VAD) into `~/.cache/music-mood-ai/`.

## Run

```bash
uv run python -m music_mood_ai
```

A dark window opens. Within ~15 seconds the app picks a track that matches your detected mood. Use **Lock** to keep the current track, **Skip** to switch immediately, **Pause detection** to release the camera and mic.

## How it works

1. Two perception workers run as separate OS processes:
   - **Face**: MediaPipe → HSEmotion → `(valence, arousal, confidence)` at ~30 fps
   - **Voice**: WebRTC AEC → RMS-VAD → Wav2Vec2-MSP-DIM regression head, emitting one estimate per detected speech segment
2. A **decision worker** late-fuses the two streams (confidence-weighted, with recency decay on voice), applies an EMA smoother, and runs a 3-state hysteresis FSM (`COLD_START → STABLE ↔ LOCKED`).
3. When the FSM detects a sustained mood shift, it emits a `TrackDecision` with target Spotify features (valence, energy, tempo) seeded from your top artists.
4. A **Spotify worker** queries the Recommendations API, picks weighted-randomly from the top candidates, and plays the chosen track on your active Connect device. The decision's "why" string surfaces in the UI alongside the now-playing panel.

See `docs/superpowers/specs/2026-04-28-music-mood-ai-design.md` for the full design.

## Tests

```bash
uv run pytest                          # unit + non-slow integration
uv run pytest -m slow                  # includes model-weight smoke tests (require network + downloads)
```

## Smoke scripts

After credentials are in `.env` and weights are downloaded, you can run two manual end-to-end smoke scripts (no UI):

```bash
uv run python scripts/smoke_perception.py   # 20 s of face + voice estimates printed to stdout
uv run python scripts/smoke_spotify.py      # OAuth + recommendation request + chosen track
```

## Build a Windows .exe (optional)

```bash
uv run pyinstaller packaging/music_mood_ai.spec
./dist/music-mood-ai/music-mood-ai.exe
```

Model weights are NOT bundled — they download to the user's cache directory on first run.

## License

MIT.
