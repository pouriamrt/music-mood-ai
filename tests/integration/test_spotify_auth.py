from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager


def test_credentials_validation():
    creds = SpotifyCredentials(
        client_id="abc", client_secret="xyz",
        redirect_uri="http://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    assert creds.client_id == "abc"


def test_auth_manager_construction(tmp_path):
    creds = SpotifyCredentials(
        client_id="abc", client_secret="xyz",
        redirect_uri="http://localhost:8765/callback",
        scope=["user-read-playback-state"],
    )
    am = build_auth_manager(creds, cache_dir=tmp_path, use_keyring=False)
    assert am is not None
