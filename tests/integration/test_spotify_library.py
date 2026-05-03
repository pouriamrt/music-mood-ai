from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from music_mood_ai.spotify.library import fetch_library, fetch_library_pool


def test_fetch_library_extracts_ids() -> None:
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


def _track_payload(tid: str, artists: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "id": tid,
        "uri": f"spotify:track:{tid}",
        "name": f"Track {tid}",
        "artists": artists,
        "album": {"name": "AL", "images": [{"url": "http://img"}]},
        "duration_ms": 200_000,
    }


def test_fetch_library_pool_dedupes_across_time_ranges_and_saved() -> None:
    client = MagicMock()
    track_t1 = _track_payload("t1", [{"id": "a1", "name": "Metal Band"}])

    def top_tracks(*, limit: int, time_range: str) -> dict[str, Any]:
        if time_range == "medium_term":
            return {"items": [track_t1, _track_payload("t2", [{"id": "a2", "name": "Jazz Cat"}])]}
        return {"items": [track_t1]}  # short_term overlaps; should be deduped

    client.current_user_top_tracks.side_effect = top_tracks
    client.current_user_saved_tracks.return_value = {
        "items": [{"track": _track_payload("t3", [{"id": "a3", "name": "Vapor Soul"}])}]
    }
    client.artists.return_value = {
        "artists": [
            {"id": "a1", "genres": ["death metal"]},
            {"id": "a2", "genres": ["jazz"]},
            {"id": "a3", "genres": ["vapor twitch"]},  # unknown genre
        ],
    }

    pool = fetch_library_pool(client)

    track_ids = {t.spotify_track_id for t in pool.tracks}
    assert track_ids == {"t1", "t2", "t3"}
    assert len(pool) == 3


def test_fetch_library_pool_assigns_mood_via_artist_genres() -> None:
    client = MagicMock()
    client.current_user_top_tracks.return_value = {
        "items": [_track_payload("t1", [{"id": "a1", "name": "Metal Band"}])],
    }
    client.current_user_saved_tracks.return_value = {"items": []}
    client.artists.return_value = {
        "artists": [{"id": "a1", "genres": ["death metal"]}]
    }

    pool = fetch_library_pool(client)
    track = next(t for t in pool.tracks if t.spotify_track_id == "t1")

    # death metal mood is high-arousal, low-valence
    assert track.mood_v < 0
    assert track.mood_a > 0.5
    assert "death metal" in track.matched_genres


def test_fetch_library_pool_neutral_when_artist_has_no_known_genres() -> None:
    client = MagicMock()
    client.current_user_top_tracks.return_value = {
        "items": [_track_payload("t1", [{"id": "a1", "name": "Vapor Soul"}])],
    }
    client.current_user_saved_tracks.return_value = {"items": []}
    client.artists.return_value = {
        "artists": [{"id": "a1", "genres": ["vapor twitch", "fartcore"]}]
    }

    pool = fetch_library_pool(client)
    track = pool.tracks[0]
    assert (track.mood_v, track.mood_a) == (0.0, 0.0)


def test_fetch_library_pool_batches_artist_lookups_at_50() -> None:
    """Spotify's /v1/artists endpoint caps batches at 50 IDs."""
    client = MagicMock()
    items = [
        _track_payload(f"t{i}", [{"id": f"a{i}", "name": f"Artist {i}"}]) for i in range(60)
    ]
    client.current_user_top_tracks.return_value = {"items": items}
    client.current_user_saved_tracks.return_value = {"items": []}
    client.artists.return_value = {"artists": []}

    fetch_library_pool(client)

    for call in client.artists.call_args_list:
        batch = call.args[0]
        assert len(batch) <= 50
    # 60 unique artists across 2 calls (50 + 10)
    assert client.artists.call_count == 2
