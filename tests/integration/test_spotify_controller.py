from unittest.mock import MagicMock

import pytest

from music_mood_ai.ipc.messages import TrackDecision
from music_mood_ai.spotify.controller import NoActiveDeviceError, SpotifyController
from music_mood_ai.spotify.library import LibraryPool, LibraryTrack


def _decision(*, target_valence: float = 0.7, target_energy: float = 0.5) -> TrackDecision:
    return TrackDecision(
        reason="cold_start",
        target_valence=target_valence,
        target_energy=target_energy,
        target_tempo=110.0,
        seed_artists=["a1"],
        seed_tracks=["t1"],
        why="why",
    )


def _track(
    track_id: str, mood_v: float, mood_a: float, *, is_mood_known: bool = True
) -> LibraryTrack:
    return LibraryTrack(
        spotify_track_id=track_id,
        spotify_uri=f"spotify:track:{track_id}",
        name=track_id.upper(),
        artists=["A"],
        artist_ids=["aid"],
        album_name="AL",
        album_art_url=None,
        duration_ms=200_000,
        mood_v=mood_v,
        mood_a=mood_a,
        matched_genres=[],
        is_mood_known=is_mood_known,
    )


def test_pick_track_returns_closest_to_target_va() -> None:
    """target_valence=0.7 → internal v=+0.4; target_energy=0.5 → internal a=0.0.
    The track at (+0.4, 0.0) should beat the one at (-0.5, +0.5)."""
    pool = LibraryPool(
        tracks=[
            _track("near", 0.4, 0.0),
            _track("far", -0.5, 0.5),
        ]
    )
    ctrl = SpotifyController(MagicMock(), top_pick_n=1)  # deterministic: top-1 weighted
    rec = ctrl.pick_track(_decision(), pool=pool, exclude_track_ids=set())
    assert rec.spotify_track_id == "near"


def test_pick_track_excludes_recent() -> None:
    pool = LibraryPool(tracks=[_track("only", 0.0, 0.0)])
    ctrl = SpotifyController(MagicMock())
    with pytest.raises(LookupError):
        ctrl.pick_track(_decision(), pool=pool, exclude_track_ids={"only"})


def test_pick_track_raises_when_pool_empty() -> None:
    ctrl = SpotifyController(MagicMock())
    with pytest.raises(LookupError):
        ctrl.pick_track(_decision(), pool=LibraryPool(), exclude_track_ids=set())


def test_pick_track_prefers_known_mood_over_closer_unknown() -> None:
    """Unknown-mood tracks default to (0,0) and would otherwise dominate
    when target is near neutral. The picker must filter them out."""
    pool = LibraryPool(
        tracks=[
            _track("unknown_neutral", 0.0, 0.0, is_mood_known=False),
            _track("known_far", 0.6, 0.6, is_mood_known=True),
        ]
    )
    # target (v=0.0, a=0.0) — unknown_neutral is closer in raw distance,
    # but it has no mood signal and must lose to the genuinely tagged track.
    decision = TrackDecision(
        reason="cold_start",
        target_valence=0.5,  # → internal v=0
        target_energy=0.5,   # → internal a=0
        target_tempo=110.0,
        seed_artists=[],
        seed_tracks=[],
        why="why",
    )
    ctrl = SpotifyController(MagicMock(), top_pick_n=1)
    rec = ctrl.pick_track(decision, pool=pool, exclude_track_ids=set())
    assert rec.spotify_track_id == "known_far"


def test_pick_track_falls_back_to_unknown_when_no_known_available() -> None:
    """If the user's library has zero genre-tagged tracks, the picker
    should still pick *something* rather than going silent."""
    pool = LibraryPool(
        tracks=[_track("only_unknown", 0.0, 0.0, is_mood_known=False)]
    )
    ctrl = SpotifyController(MagicMock(), top_pick_n=1)
    rec = ctrl.pick_track(_decision(), pool=pool, exclude_track_ids=set())
    assert rec.spotify_track_id == "only_unknown"


def test_pick_track_does_not_call_deprecated_recommendations_endpoint() -> None:
    """Regression guard: ensure we don't accidentally re-introduce the
    /v1/recommendations call (deprecated for new apps 2024-11-27)."""
    client = MagicMock()
    pool = LibraryPool(tracks=[_track("t", 0.0, 0.0)])
    ctrl = SpotifyController(client)
    ctrl.pick_track(_decision(), pool=pool, exclude_track_ids=set())
    client.recommendations.assert_not_called()


def test_play_requires_active_device() -> None:
    client = MagicMock()
    client.devices.return_value = {"devices": []}
    ctrl = SpotifyController(client)
    with pytest.raises(NoActiveDeviceError):
        ctrl.play_uri("spotify:track:x")


def test_play_calls_start_playback() -> None:
    client = MagicMock()
    client.devices.return_value = {"devices": [{"id": "dev1", "is_active": True}]}
    ctrl = SpotifyController(client)
    ctrl.play_uri("spotify:track:x")
    client.start_playback.assert_called_once_with(device_id="dev1", uris=["spotify:track:x"])


def test_now_playing_returns_none_when_nothing_playing() -> None:
    client = MagicMock()
    client.current_playback.return_value = None
    ctrl = SpotifyController(client)
    assert ctrl.now_playing() is None
