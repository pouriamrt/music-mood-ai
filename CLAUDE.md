# music-mood-ai — project guidance

Local Python desktop app: webcam + mic → multimodal emotion fusion → Spotify auto-DJ. Five processes (face, voice, decision, spotify, Qt UI) supervised by `launcher.py`. Design + plan + execution report under `docs/superpowers/`.

## Run / test

```bash
uv run python -m music_mood_ai          # full app
uv run pytest                            # 135 tests, ~18s
uv run mypy src/                         # one pre-existing cv2 stub error, ignore
uv run ruff check src/ tests/
```

## Hard-won gotchas

These are landmines we've stepped on. Read before changing the relevant area.

### Spotify API

- **`/v1/recommendations` and `/v1/audio-features` are gone for new apps** (deprecated 2024-11-27). Do not reintroduce them — there's a regression test in `tests/integration/test_spotify_controller.py::test_pick_track_does_not_call_deprecated_recommendations_endpoint`. Mood matching happens locally via `decision/genre_mood.GENRE_MOOD` over `spotify/library.fetch_library_pool`.
- **OAuth requires HTTPS + IP**. Spotify's runtime accepts `https://127.0.0.1:8765/callback` only — `localhost` is rejected even with HTTPS, even if the dashboard let you save it. `spotify/auth.HttpsSpotifyOAuth` runs a local TLS server using a self-signed cert from `spotify/cert.py`.
- **Required scopes** include `user-library-read` (for the saved-tracks pool) plus playback control. Spotipy's `_is_scope_subset` will force re-auth if you change the scope set.
- **Active device required**: programmatic `start_playback` returns 404 if no device is "active". User must open Spotify and play a track once to register the machine. Surface as `NoActiveDeviceError`, not a generic 404.

### Recommender / mood ranking

- **Never default unknown-mood tracks to `(0, 0)`** — they will dominate the candidate pool whenever the user's mood is near neutral. `LibraryTrack.is_mood_known=False` means "exclude from ranking unless the eligible pool is empty". The fallback to the full pool exists so the app never goes silent on a bare library.
- **`aggregate_mood_known` is the canonical aggregator** for ranking. Plain `aggregate_mood` is kept for backward compat but loses the known/unknown distinction.
- **Genre dictionary additions matter**: ~85 entries cover the most common Spotify tags. Substring matching with longest-key-wins handles fine-grained tags (`indietronica` → `indie`, `tropical house` → `house`, `melodic death metal` → `death metal`). Adding a new key with a substring of an existing key changes resolution — be deliberate.

### Perception / camera

- **DSHOW silently ignores `CAP_PROP_FRAME_WIDTH/HEIGHT`** on many Windows webcams. `face_worker` resizes every frame to the configured ring shape; without that, `SharedFrameRing.write` raises `ValueError` on shape mismatch and the worker dies in a respawn loop. Symptom: stale webcam preview in the UI but emotion text keeps updating (the worker reaches `model.infer` once per respawn but never `ring.write`).
- **DSHOW preferred over MSMF on Windows**. MSMF leaks device handles after `Ctrl+C` for 30+ seconds with `MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED` (-1072875772). `camera.open_camera` tries DSHOW first and validates with a real `read()`, not just `isOpened()`.
- **mediapipe is unusable on Python 3.13**. The 0.10.35 wheel ships with the `mp.solutions` namespace stripped and the Tasks API incomplete. We use OpenCV YuNet (`face_detector.YuNetDetector`) instead. Don't reintroduce mediapipe.
- **Voice classifier weights are randomly initialized**. The Wav2Vec2-MSP-DIM model loads but `classifier.weight`, `projector.weight`, etc. are missing — the model produces garbage VA estimates. `voice` confidence is therefore ~0.00 in the fused output, and only `face` meaningfully contributes. Known issue, not yet fixed.

### Qt / UI

- **No `pyqtgraph` for live widgets on Windows.** It segfaults inside the Qt event loop after a few seconds. We use raw `QLabel + QImage + QPixmap` for the webcam, `QPainter` for the VA plane, and `QProgressBar` for mic level. `pg.setConfigOptions(useOpenGL=False, antialias=True)` is set at module import in `__main__.py` defensively.
- **No `QNetworkAccessManager` for HTTPS** — missing OpenSSL DLLs on Windows cause an access violation. Album art uses `httpx.Client` on a `QThread` (`ui/widgets/now_playing.py`).
- **Wrap every `_tick` step in try/except**. An unhandled exception in a Qt slot can corrupt the event loop on Windows.

### Logging

- **Never use loguru `enqueue=True`**. The queue-reader thread causes Windows access violations. `utils/logging.py` writes synchronously.

### Multiprocessing

- **`spawn` start method only**. Workers re-import everything; they cannot inherit Qt/cv2 state from the parent.
- **Bounded respawn**: `launcher.MAX_RESPAWNS=5`. After that the child is marked `fatal` and the supervisor stops trying. Defensive try/except around `Process.start()` because Qt's process mitigation policies can raise `PermissionError` mid-session.
- **`utils/process_cleanup.kill_orphan_workers()` runs at startup** to reap python `spawn_main` processes from a prior crash that didn't clean up.

## Configuration knobs (`config.toml`)

| Section | Key | Effect |
|---|---|---|
| `[policy]` | `magnitude_threshold` | How big a mood shift before the picker fires (smaller = more sensitive). Default 0.20. |
| `[policy]` | `stability_threshold` | Mood must be stable below this stddev for a switch to count as "sustained". Default 0.25. |
| `[policy]` | `min_inter_switch_s` | Minimum seconds between auto-switches (excluding track-end). Default 20.0. |
| `[recommender]` | `candidates_n` | How many top-ranked tracks to consider before weighted-random pick. Default 20. |
| `[recommender]` | `top_pick_n` | Weighted-random pool size (smaller = more deterministic). Default 5. |
| `[face]` | `frame_width / frame_height` | Configured camera resolution. If your camera ignores this, frames get resized in-process — set these to your camera's native size to skip the resize cost. |

Live policy state is logged every 5 s by `decision_worker` (`state=... mag=X/threshold stddev=Y/threshold cooldown=Zs fires=...`) so you can see exactly which gate is blocking a switch.

## Conventions

- **Immutable data**: dataclasses are `frozen=True` where possible (`LibraryTrack`, `LibrarySnapshot`, `TrackRecommendation`).
- **Type annotations** on every public function; `from __future__ import annotations` at the top of every module.
- **Tests live in `tests/unit/` and `tests/integration/`**. Slow tests marked `@pytest.mark.slow`.
- **Don't add comments that restate the code**. Reserve them for *why* — hidden constraints, gotchas like the ones above, or workarounds for specific bugs (with enough context to know when the workaround is safe to remove).
- **Use `logger`, not `print`**.
