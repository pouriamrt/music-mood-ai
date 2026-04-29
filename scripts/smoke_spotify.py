"""Authenticate to Spotify, fetch top artists, request a recommendation, print it.

Manual smoke test for M2. Requires Spotify Premium, valid .env credentials, and
an active Spotify Connect device (Spotify desktop client running).
"""

from __future__ import annotations

from spotipy import Spotify

from music_mood_ai.config import Settings
from music_mood_ai.decision.recommender import build_decision
from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager
from music_mood_ai.spotify.controller import SpotifyController
from music_mood_ai.spotify.library import fetch_library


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

    fused = FusedMood(
        valence=0.5,
        arousal=0.3,
        confidence=0.9,
        contributors={"face": 1.0, "voice": 0.0},
        smoothed_window_s=5.0,
        ts=0.0,
    )
    decision = build_decision(
        reason="cold_start",
        fused=fused,
        prior_fused=None,
        seed_artists=snap.top_artist_ids,
        seed_tracks=snap.top_track_ids,
    )
    print(f"why: {decision.why}")

    ctrl = SpotifyController(sp)
    rec = ctrl.pick_track(decision, exclude_track_ids=set())
    print(f"picked: {rec.name} — {', '.join(rec.artists)}")


if __name__ == "__main__":
    main()
