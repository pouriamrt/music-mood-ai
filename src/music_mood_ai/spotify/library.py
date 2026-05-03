from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spotipy import Spotify

from music_mood_ai.decision.genre_mood import aggregate_mood_known


@dataclass(frozen=True)
class LibrarySnapshot:
    top_artist_ids: list[str]
    top_track_ids: list[str]


@dataclass(frozen=True)
class LibraryTrack:
    """A single track from the user's library, pre-scored by mood."""

    spotify_track_id: str
    spotify_uri: str
    name: str
    artists: list[str]              # display names
    artist_ids: list[str]
    album_name: str
    album_art_url: str | None
    duration_ms: int
    mood_v: float                   # in [-1, +1] from genre aggregation
    mood_a: float                   # in [-1, +1] from genre aggregation
    matched_genres: list[str]       # genres that contributed to mood (for "why")
    is_mood_known: bool             # False when no artist genre matched our dict


@dataclass(frozen=True)
class LibraryPool:
    """Pre-fetched, mood-scored pool of tracks usable for offline ranking.

    Built once at spotify_worker startup. Replaces the deprecated
    ``/v1/recommendations`` endpoint by giving us a local candidate set
    where every track already carries an estimated (v, a) derived from
    its artists' Spotify genre tags.
    """

    tracks: list[LibraryTrack] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tracks)


def fetch_library(client: Spotify, *, n_artists: int = 10, n_tracks: int = 10) -> LibrarySnapshot:
    """Lightweight snapshot of top artists/tracks (kept for the smoke script)."""
    artists = client.current_user_top_artists(limit=n_artists, time_range="medium_term") or {}
    tracks = client.current_user_top_tracks(limit=n_tracks, time_range="medium_term") or {}
    artist_ids = [a["id"] for a in artists.get("items", []) if a.get("id")]
    track_ids = [t["id"] for t in tracks.get("items", []) if t.get("id")]
    return LibrarySnapshot(top_artist_ids=artist_ids, top_track_ids=track_ids)


def fetch_library_pool(
    client: Spotify, *, max_top: int = 50, max_saved: int = 50
) -> LibraryPool:
    """Build a mood-scored candidate pool from the user's Spotify library.

    Pulls top tracks (medium and short term) plus saved tracks, dedupes,
    fetches genre tags for every unique artist, and computes a track-level
    (valence, arousal) by averaging the genre vectors of the track's
    artists.
    """
    raw_tracks: dict[str, dict[str, Any]] = {}
    for time_range in ("medium_term", "short_term"):
        page = client.current_user_top_tracks(limit=max_top, time_range=time_range) or {}
        for item in page.get("items", []) or []:
            tid = item.get("id")
            if tid and tid not in raw_tracks:
                raw_tracks[tid] = item

    # Spotify caps current_user_saved_tracks at 50 per call; pagination
    # would be needed beyond that. Keep a single page for now — the top
    # tracks above already give us the bulk of the candidate set.
    saved = client.current_user_saved_tracks(limit=max_saved) or {}
    for entry in saved.get("items", []) or []:
        item = entry.get("track") or {}
        tid = item.get("id")
        if tid and tid not in raw_tracks:
            raw_tracks[tid] = item

    artist_ids = sorted({
        a["id"]
        for t in raw_tracks.values()
        for a in t.get("artists", [])
        if a.get("id")
    })
    artist_genres = _fetch_artist_genres(client, artist_ids)

    pool: list[LibraryTrack] = []
    for item in raw_tracks.values():
        ids = [a["id"] for a in item.get("artists", []) if a.get("id")]
        names = [a.get("name", "") for a in item.get("artists", [])]
        artist_tags = [g for aid in ids for g in artist_genres.get(aid, [])]
        (v, a), known, matched = aggregate_mood_known(artist_tags)
        images = item.get("album", {}).get("images") or []
        pool.append(
            LibraryTrack(
                spotify_track_id=item["id"],
                spotify_uri=item.get("uri", f"spotify:track:{item['id']}"),
                name=item.get("name", ""),
                artists=names,
                artist_ids=ids,
                album_name=item.get("album", {}).get("name", ""),
                album_art_url=images[0]["url"] if images else None,
                duration_ms=item.get("duration_ms", 0),
                mood_v=v,
                mood_a=a,
                matched_genres=matched,
                is_mood_known=known,
            )
        )
    return LibraryPool(tracks=pool)


def _fetch_artist_genres(client: Spotify, artist_ids: list[str]) -> dict[str, list[str]]:
    """Batch-fetch genre tags for ``artist_ids`` (Spotify caps batches at 50)."""
    out: dict[str, list[str]] = {}
    for i in range(0, len(artist_ids), 50):
        batch = artist_ids[i : i + 50]
        resp = client.artists(batch) or {}
        for a in resp.get("artists", []) or []:
            aid = a.get("id")
            if aid:
                out[aid] = list(a.get("genres", []) or [])
    return out
