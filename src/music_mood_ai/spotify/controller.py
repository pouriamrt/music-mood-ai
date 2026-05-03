from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from spotipy import Spotify
from spotipy.exceptions import SpotifyException

from music_mood_ai.ipc.messages import NowPlaying, TrackDecision
from music_mood_ai.spotify.library import LibraryPool, LibraryTrack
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
        pool: LibraryPool,
        exclude_track_ids: set[str],
        candidates_n: int = 20,
    ) -> TrackRecommendation:
        """Pick a track from the user's library matching the mood targets.

        Replaces the deprecated ``/v1/recommendations`` call (gone for new
        apps since 2024-11-27). Ranks ``pool`` tracks by L2 distance from
        ``decision``'s target (v, a), then weighted-random selects from the
        top ``self._top_pick_n`` for variety.

        ``decision.target_valence`` and ``decision.target_energy`` arrive
        in the legacy [0, 1] Spotify scale; the pool's mood vectors are in
        [-1, +1], so we unscale the targets before comparison.

        Only tracks with ``is_mood_known=True`` (at least one artist genre
        matched our dictionary) are eligible — otherwise tracks with no
        genre information default to (0, 0) and crowd out genuinely
        mood-tagged candidates whenever the target is near neutral. If
        the known-mood pool is too small to satisfy the request after
        the exclusion set is applied, fall back to the full pool.
        """
        if not pool.tracks:
            raise LookupError("Library pool is empty — no candidates")

        target_v = 2.0 * decision.target_valence - 1.0
        target_a = 2.0 * decision.target_energy - 1.0

        eligible = [
            t for t in pool.tracks
            if t.is_mood_known and t.spotify_track_id not in exclude_track_ids
        ]
        if not eligible:
            # Either every mood-known track is in the recent-played set, or
            # nothing in the user's library has a tag we recognise — degrade
            # gracefully so the app keeps playing rather than going silent.
            eligible = [
                t for t in pool.tracks
                if t.spotify_track_id not in exclude_track_ids
            ]
            logger.warning(
                "controller: no mood-known candidates available — "
                f"falling back to full pool ({len(eligible)} tracks)"
            )
        if not eligible:
            raise LookupError("All library candidates are in the recent-played exclusion set")

        ranked: list[tuple[float, LibraryTrack]] = sorted(
            ((_distance(t, target_v, target_a), t) for t in eligible),
            key=lambda kv: kv[0],
        )[:candidates_n]

        top = ranked[: self._top_pick_n]
        logger.info(
            f"controller: target=({target_v:+.2f},{target_a:+.2f}) "
            f"top={[(round(d, 2), t.name, round(t.mood_v, 2), round(t.mood_a, 2)) for d, t in top]}"
        )
        weights = [1.0 / (i + 1) for i in range(len(top))]
        _, chosen = random.choices(top, weights=weights, k=1)[0]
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


def _distance(track: LibraryTrack, target_v: float, target_a: float) -> float:
    return math.hypot(track.mood_v - target_v, track.mood_a - target_a)


def _to_recommendation(track: LibraryTrack) -> TrackRecommendation:
    return TrackRecommendation(
        spotify_track_id=track.spotify_track_id,
        spotify_uri=track.spotify_uri,
        name=track.name,
        artists=track.artists,
        album_name=track.album_name,
        album_art_url=track.album_art_url,
        duration_ms=track.duration_ms,
    )
