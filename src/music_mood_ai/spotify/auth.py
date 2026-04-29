from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import keyring
from spotipy.cache_handler import CacheHandler
from spotipy.oauth2 import SpotifyOAuth

KEYRING_SERVICE: Final[str] = "music-mood-ai"
KEYRING_USERNAME: Final[str] = "spotify-token"

DEFAULT_SCOPES: Final[tuple[str, ...]] = (
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
    "user-top-read",
    "playlist-read-private",
)


@dataclass(frozen=True)
class SpotifyCredentials:
    client_id: str
    client_secret: str
    redirect_uri: str = "http://localhost:8765/callback"
    scope: list[str] = field(default_factory=lambda: list(DEFAULT_SCOPES))


class KeyringCacheHandler(CacheHandler):  # type: ignore[misc]
    """Stores Spotify token JSON in OS keychain rather than on disk."""

    def get_cached_token(self) -> dict[str, object] | None:
        raw = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        return dict(json.loads(raw)) if raw else None

    def save_token_to_cache(self, token_info: dict[str, object]) -> None:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, json.dumps(token_info))


def build_auth_manager(
    creds: SpotifyCredentials,
    *,
    cache_dir: Path | None = None,
    use_keyring: bool = True,
) -> SpotifyOAuth:
    cache_handler: CacheHandler
    if use_keyring:
        cache_handler = KeyringCacheHandler()
    else:
        assert cache_dir is not None
        cache_path = cache_dir / "spotify-token.json"

        class _PathHandler(CacheHandler):  # type: ignore[misc]
            def get_cached_token(self) -> dict[str, object] | None:
                if cache_path.exists():
                    return dict(json.loads(cache_path.read_text(encoding="utf-8")))
                return None

            def save_token_to_cache(self, token_info: dict[str, object]) -> None:
                cache_path.write_text(json.dumps(token_info), encoding="utf-8")

        cache_handler = _PathHandler()
    return SpotifyOAuth(
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        redirect_uri=creds.redirect_uri,
        scope=" ".join(creds.scope),
        open_browser=True,
        cache_handler=cache_handler,
    )
