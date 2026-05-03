from pathlib import Path

import pytest

from music_mood_ai.spotify.auth import (
    DEFAULT_REDIRECT_URI,
    DEFAULT_SCOPES,
    HttpsSpotifyOAuth,
    SpotifyCredentials,
    build_auth_manager,
)


def test_default_redirect_uri_is_https() -> None:
    creds = SpotifyCredentials(client_id="abc", client_secret="xyz")
    assert creds.redirect_uri == DEFAULT_REDIRECT_URI
    assert creds.redirect_uri.startswith("https://")


def test_default_scopes_cover_library_pool_endpoints() -> None:
    """Regression guard: /v1/me/tracks (saved) needs user-library-read.
    Forgetting it gives a 403 'Insufficient client scope' at runtime."""
    assert "user-library-read" in DEFAULT_SCOPES
    assert "user-top-read" in DEFAULT_SCOPES
    assert "user-modify-playback-state" in DEFAULT_SCOPES


def test_credentials_validation() -> None:
    creds = SpotifyCredentials(
        client_id="abc",
        client_secret="xyz",
        redirect_uri="https://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    assert creds.client_id == "abc"


def test_auth_manager_is_https_subclass(tmp_path: Path) -> None:
    creds = SpotifyCredentials(
        client_id="abc",
        client_secret="xyz",
        redirect_uri="https://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    am = build_auth_manager(
        creds, cache_dir=tmp_path, use_keyring=False, cert_dir=tmp_path / "cert"
    )
    assert isinstance(am, HttpsSpotifyOAuth)


def test_cert_dir_is_lazy_no_cert_until_oauth(tmp_path: Path) -> None:
    """Constructing the auth manager must not generate a cert — only the
    actual OAuth round-trip should. This keeps `Settings.load()` fast and
    side-effect-free."""
    cert_dir = tmp_path / "cert"
    creds = SpotifyCredentials(client_id="abc", client_secret="xyz")
    build_auth_manager(creds, cache_dir=tmp_path, use_keyring=False, cert_dir=cert_dir)
    assert not cert_dir.exists() or not list(cert_dir.iterdir())


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "https://localhost:8765/callback",
        "https://127.0.0.1:8765/callback",
    ],
)
def test_supports_localhost_and_loopback_https(tmp_path: Path, redirect_uri: str) -> None:
    creds = SpotifyCredentials(
        client_id="abc", client_secret="xyz", redirect_uri=redirect_uri
    )
    am = build_auth_manager(
        creds, cache_dir=tmp_path, use_keyring=False, cert_dir=tmp_path / "cert"
    )
    assert am.redirect_uri == redirect_uri
