from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from spotipy import Spotify
from spotipy.exceptions import SpotifyException

from music_mood_ai.ipc.messages import NowPlaying, TrackDecision
from music_mood_ai.utils.logging import logger


class NoActiveDeviceError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackRecommendation:
    spotify_track_id: str
    spotify_uri: str
    name: str
    artists: list[str]
    album_name: str
    album_art_url: str | None
    duration_ms: int


class SpotifyController:
    def __init__(self, client: Spotify, *, top_pick_n: int = 5) -> None:
        self._client = client
        self._top_pick_n = top_pick_n

    def pick_track(
        self,
        decision: TrackDecision,
        *,
        exclude_track_ids: set[str],
        candidates_n: int = 20,
    ) -> TrackRecommendation:
        recs = self._client.recommendations(
            seed_artists=decision.seed_artists or None,
            seed_tracks=decision.seed_tracks or None,
            target_valence=decision.target_valence,
            target_energy=decision.target_energy,
            target_tempo=decision.target_tempo,
            limit=candidates_n,
        ) or {}
        candidates = [
            t for t in recs.get("tracks", [])
            if t.get("id") and t["id"] not in exclude_track_ids
        ]
        if not candidates:
            raise LookupError("No recommendations available after exclusions")
        # Weighted-random over top N by inverse rank as a relevance proxy.
        top = candidates[: self._top_pick_n]
        weights = [1.0 / (i + 1) for i in range(len(top))]
        chosen = random.choices(top, weights=weights, k=1)[0]
        return _to_recommendation(chosen)

    def play_uri(self, uri: str) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError(
                "No active Spotify device. Start the Spotify desktop app or "
                "phone client and play any track once to register the device."
            )
        self._with_retry(lambda: self._client.start_playback(device_id=device_id, uris=[uri]))

    def queue_uri(self, uri: str) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError("No active device for queue")
        self._with_retry(lambda: self._client.add_to_queue(uri, device_id=device_id))

    def skip(self) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            raise NoActiveDeviceError("No active device for skip")
        self._with_retry(lambda: self._client.next_track(device_id=device_id))

    def pause(self) -> None:
        device_id = self._active_device_id()
        if device_id is None:
            return
        self._with_retry(lambda: self._client.pause_playback(device_id=device_id))

    def now_playing(self) -> NowPlaying | None:
        playback = self._client.current_playback()
        if not playback or not playback.get("item"):
            return None
        item = playback["item"]
        images = item.get("album", {}).get("images", [])
        return NowPlaying(
            spotify_track_id=item["id"],
            track_name=item["name"],
            artists=[a["name"] for a in item.get("artists", [])],
            album_name=item.get("album", {}).get("name", ""),
            album_art_url=images[0]["url"] if images else None,
            duration_ms=item.get("duration_ms", 0),
            progress_ms=playback.get("progress_ms") or 0,
            is_playing=playback.get("is_playing", False),
            ts=time.monotonic(),
        )

    def _active_device_id(self) -> str | None:
        devs = self._client.devices() or {}
        for d in devs.get("devices", []):
            if d.get("is_active"):
                did: str = d.get("id")
                return did
        all_devs = devs.get("devices", [])
        if all_devs:
            did2: str = all_devs[0]["id"]
            return did2
        return None

    def _with_retry(self, fn: Callable[[], None], *, max_attempts: int = 4) -> None:
        for attempt in range(max_attempts):
            try:
                fn()
                return
            except SpotifyException as e:
                if e.http_status == 429:
                    wait_str = "1"
                    if hasattr(e, "headers") and e.headers:
                        wait_str = e.headers.get("Retry-After", "1")
                    wait = int(wait_str)
                    logger.warning(f"Spotify 429, retry in {wait}s (attempt {attempt + 1})")
                    time.sleep(wait)
                    continue
                raise


def _to_recommendation(track: dict[str, Any]) -> TrackRecommendation:
    images = track.get("album", {}).get("images", [])
    return TrackRecommendation(
        spotify_track_id=track["id"],
        spotify_uri=track["uri"],
        name=track["name"],
        artists=[a["name"] for a in track.get("artists", [])],
        album_name=track.get("album", {}).get("name", ""),
        album_art_url=images[0]["url"] if images else None,
        duration_ms=track.get("duration_ms", 0),
    )
