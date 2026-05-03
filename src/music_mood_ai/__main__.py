from __future__ import annotations

import faulthandler
import platform
import sys
import traceback
from multiprocessing import Process
from pathlib import Path

from spotipy import Spotify

from music_mood_ai.config import Settings
from music_mood_ai.decision.decision_worker import run_decision_worker
from music_mood_ai.launcher import Launcher
from music_mood_ai.perception.face_worker import run_face_worker
from music_mood_ai.perception.voice_worker import run_voice_worker
from music_mood_ai.persistence.db import Database
from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager
from music_mood_ai.spotify.library import fetch_library
from music_mood_ai.spotify.spotify_worker import run_spotify_worker

# Surface segfaults/aborts in any of the bound C libs (cv2, PySide6, torch,
# sounddevice) as a Python traceback instead of a silent exit.
faulthandler.enable()

FRAME_RING_NAME = "music_mood_ai_frames"


def _data_dir() -> Path:
    if sys.platform == "win32":
        base = Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path.home() / ".local" / "share"
    return base / "music-mood-ai"


def main(argv: list[str] | None = None) -> int:
    from music_mood_ai.utils.process_cleanup import kill_orphan_workers

    killed = kill_orphan_workers()
    if killed:
        print(f"main: killed {killed} orphan worker(s) from prior run", file=sys.stderr)

    settings = Settings.load()

    # Permission probes + first-run model download (UI splash) before workers spin up.
    from PySide6.QtWidgets import QApplication, QMessageBox

    qa = QApplication.instance()
    if not isinstance(qa, QApplication):
        qa = QApplication(sys.argv)

    from music_mood_ai.ui.first_run import FirstRunSplash, probe_permissions

    cam_ok, mic_ok, err = probe_permissions()
    if not (cam_ok and mic_ok):
        QMessageBox.critical(None, "Setup error", err)
        return 1

    weights_cache = Path(settings.paths.weights_cache).expanduser()
    if not weights_cache.exists() or not any(weights_cache.iterdir()):
        splash = FirstRunSplash(weights_cache)
        splash.exec()

    db_path = _data_dir() / "data.db"
    db = Database(path=db_path)
    session_id = db.start_session(app_version="0.1.0", machine=platform.node())

    creds = SpotifyCredentials(
        client_id=settings.spotify_client_id,
        client_secret=settings.spotify_client_secret,
        redirect_uri=settings.spotify_redirect_uri,
    )
    sp = Spotify(auth_manager=build_auth_manager(creds))
    snapshot = fetch_library(sp, n_artists=5, n_tracks=3)

    launcher = Launcher(settings=settings)
    launcher.db = db
    launcher.session_id = session_id

    launcher.register(
        "face_worker",
        lambda: Process(
            target=run_face_worker,
            kwargs={
                "settings": settings,
                "estimates_q": launcher.queues.emotion_estimates,
                "heartbeat_q": launcher.queues.heartbeat,
                "frame_ring_name": FRAME_RING_NAME,
                "stop_flag": launcher.stop_flag,
            },
        ),
    )
    launcher.register(
        "voice_worker",
        lambda: Process(
            target=run_voice_worker,
            kwargs={
                "settings": settings,
                "estimates_q": launcher.queues.emotion_estimates,
                "mic_meter_q": launcher.queues.mic_meter,
                "heartbeat_q": launcher.queues.heartbeat,
                "music_active": launcher.queues.music_active,
                "stop_flag": launcher.stop_flag,
            },
        ),
    )
    launcher.register(
        "decision_worker",
        lambda: Process(
            target=run_decision_worker,
            kwargs={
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
            },
        ),
    )
    launcher.register(
        "spotify_worker",
        lambda: Process(
            target=run_spotify_worker,
            kwargs={
                "settings": settings,
                "decision_q": launcher.queues.decision,
                "now_playing_q": launcher.queues.now_playing,
                "heartbeat_q": launcher.queues.heartbeat,
                "control_q": launcher.queues.control,
                "music_active": launcher.queues.music_active,
                "db_path": str(db_path),
                "session_id": session_id,
                "stop_flag": launcher.stop_flag,
            },
        ),
    )

    launcher.start()

    from music_mood_ai.ui.main_window import MainWindow
    from music_mood_ai.ui.theme import apply_dark_theme

    apply_dark_theme(qa)
    try:
        win = MainWindow(launcher, settings, frame_ring_name=FRAME_RING_NAME)
        win.attach_db(db, session_id)
        win.show()
        rc = qa.exec()
    except BaseException:
        traceback.print_exc()
        launcher.shutdown()
        raise
    if rc != 0:
        print(f"main: Qt event loop returned non-zero exit code {rc}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
