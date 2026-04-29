from __future__ import annotations

from dataclasses import dataclass

from spotipy import Spotify


@dataclass(frozen=True)
class LibrarySnapshot:
    top_artist_ids: list[str]
    top_track_ids: list[str]


def fetch_library(client: Spotify, *, n_artists: int = 10, n_tracks: int = 10) -> LibrarySnapshot:
    artists = client.current_user_top_artists(limit=n_artists, time_range="medium_term") or {}
    tracks = client.current_user_top_tracks(limit=n_tracks, time_range="medium_term") or {}
    artist_ids = [a["id"] for a in artists.get("items", []) if a.get("id")]
    track_ids = [t["id"] for t in tracks.get("items", []) if t.get("id")]
    return LibrarySnapshot(top_artist_ids=artist_ids, top_track_ids=track_ids)
