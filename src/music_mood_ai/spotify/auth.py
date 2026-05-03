from __future__ import annotations

import errno
import json
import logging
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlparse

import keyring
from spotipy.cache_handler import CacheHandler
from spotipy.exceptions import SpotifyOauthError
from spotipy.oauth2 import SpotifyOAuth, SpotifyStateError, start_local_http_server

from music_mood_ai.spotify.cert import ensure_self_signed_cert

KEYRING_SERVICE: Final[str] = "music-mood-ai"
KEYRING_USERNAME: Final[str] = "spotify-token"
DEFAULT_CERT_DIR: Final[Path] = Path("~/.cache/music-mood-ai/cert").expanduser()
DEFAULT_REDIRECT_URI: Final[str] = "https://127.0.0.1:8765/callback"
OAUTH_CALLBACK_TIMEOUT_S: Final[float] = 300.0
OAUTH_CALLBACK_TICK_S: Final[float] = 1.0

DEFAULT_SCOPES: Final[tuple[str, ...]] = (
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
    "user-top-read",
    "user-library-read",          # /v1/me/tracks (Liked Songs) for the library pool
    "playlist-read-private",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpotifyCredentials:
    client_id: str
    client_secret: str
    redirect_uri: str = DEFAULT_REDIRECT_URI
    scope: list[str] = field(default_factory=lambda: list(DEFAULT_SCOPES))


class KeyringCacheHandler(CacheHandler):  # type: ignore[misc]
    """Stores Spotify token JSON in OS keychain rather than on disk."""

    def get_cached_token(self) -> dict[str, object] | None:
        raw = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        return dict(json.loads(raw)) if raw else None

    def save_token_to_cache(self, token_info: dict[str, object]) -> None:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, json.dumps(token_info))


class HttpsSpotifyOAuth(SpotifyOAuth):  # type: ignore[misc]
    """SpotifyOAuth variant that handles ``https://`` redirect URIs.

    The vanilla ``SpotifyOAuth.get_auth_response`` only starts a local
    callback server when ``scheme == "http"``; with ``https://`` it falls
    back to the manual paste prompt. We override that path to wrap the
    socket with a TLS context backed by a self-signed cert (see
    ``cert.py``).
    """

    def __init__(self, *args: Any, cert_dir: Path | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cert_dir = cert_dir or DEFAULT_CERT_DIR

    def get_auth_response(self, open_browser: bool | None = None) -> str:
        redirect_info = urlparse(self.redirect_uri)
        host = redirect_info.hostname
        port = redirect_info.port

        if open_browser is None:
            open_browser = self.open_browser

        is_local_https = (
            redirect_info.scheme == "https"
            and host in ("127.0.0.1", "localhost")
            and port is not None
        )
        if open_browser and is_local_https:
            assert port is not None  # narrowed by is_local_https
            return str(
                self._get_auth_response_local_https_server(
                    port, hostname=host or "localhost"
                )
            )

        return str(super().get_auth_response(open_browser=open_browser))

    def _get_auth_response_local_https_server(self, redirect_port: int, *, hostname: str) -> str:
        cert_path, key_path = ensure_self_signed_cert(self._cert_dir, hostname=hostname)

        try:
            server = start_local_http_server(redirect_port)
        except OSError as e:
            if e.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", 10048)):
                raise SpotifyOauthError(
                    f"Port {redirect_port} is already in use. Spotify OAuth needs this "
                    f"exact port to match the registered redirect URI "
                    f"({self.redirect_uri}). Stop any other process bound to it and retry."
                ) from e
            raise

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        server.socket = context.wrap_socket(server.socket, server_side=True)

        # Browsers typically abort the first TLS connection at the self-signed
        # cert warning (no GET is sent), then open a *fresh* connection after
        # the user clicks "Proceed". A single handle_request() returns after the
        # first failed handshake, leaving nothing listening for the real
        # callback. Loop until auth lands or we hit the deadline.
        server.timeout = OAUTH_CALLBACK_TICK_S
        self._open_auth_url()
        deadline = time.monotonic() + OAUTH_CALLBACK_TIMEOUT_S
        while (
            server.auth_code is None
            and server.error is None
            and time.monotonic() < deadline
        ):
            try:
                server.handle_request()
            except (ssl.SSLError, OSError) as exc:
                logger.debug("oauth callback: dropping transient socket error: %s", exc)
                continue

        if server.error is not None:
            raise server.error
        if self.state is not None and server.state != self.state:
            raise SpotifyStateError(self.state, server.state)
        if server.auth_code is not None:
            return str(server.auth_code)
        raise SpotifyOauthError(
            f"Timed out waiting for the OAuth callback at {self.redirect_uri}. "
            f"You must accept the self-signed cert warning in your browser "
            f"(click 'Advanced' → 'Proceed to 127.0.0.1') so the redirect can "
            f"land. Re-run the app to retry."
        )


def build_auth_manager(
    creds: SpotifyCredentials,
    *,
    cache_dir: Path | None = None,
    use_keyring: bool = True,
    cert_dir: Path | None = None,
) -> HttpsSpotifyOAuth:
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
    return HttpsSpotifyOAuth(
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        redirect_uri=creds.redirect_uri,
        scope=" ".join(creds.scope),
        open_browser=True,
        cache_handler=cache_handler,
        cert_dir=cert_dir,
    )
