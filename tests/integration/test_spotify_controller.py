from unittest.mock import MagicMock

import pytest

from music_mood_ai.ipc.messages import TrackDecision
from music_mood_ai.spotify.controller import NoActiveDeviceError, SpotifyController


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
