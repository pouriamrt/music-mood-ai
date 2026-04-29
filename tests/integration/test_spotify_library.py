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
