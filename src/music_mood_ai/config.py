from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FaceConfig(BaseSettings):
    camera_index: int = 0
    target_fps: int = 30
    frame_width: int = 1280
    frame_height: int = 720
    no_face_grace_s: float = 1.0


class VoiceConfig(BaseSettings):
    sample_rate: int = 16000
    block_ms: int = 20
    # Silero VAD probability threshold (0..1). 0.5 is the model's recommended
    # default — at lower values speech detection becomes oversensitive to
    # transient noise; at higher values quiet speech is missed.
    vad_threshold: float = 0.5
    buffer_min_s: float = 1.5
    buffer_max_s: float = 3.0
    aec_enabled: bool = True
    # When True: skip the loopback-AEC pipeline AND ignore the music-active
    # mic gate. Use this when the user is on headphones so the mic can't
    # pick up our own playback — both safeties are then unnecessary
    # overhead. Default False because speakers are the more common setup.
    assume_headphones: bool = False


class FusionConfig(BaseSettings):
    face_freshness_s: float = 1.0
    tau_voice_s: float = 4.0
    ema_window_s: float = 5.0


class PolicyConfig(BaseSettings):
    # Defaults must match config.toml — when the TOML is missing (packaged
    # build run from a different cwd, tests constructing Settings() directly,
    # or partial [policy] override), Pydantic silently fills from here.
    cold_start_s: float = 10.0
    magnitude_threshold: float = 0.20
    stability_threshold: float = 0.25
    min_inter_switch_s: float = 20.0


class RecommenderConfig(BaseSettings):
    seed_artists_n: int = 2
    seed_tracks_n: int = 1
    candidates_n: int = 20
    top_pick_n: int = 5
    exclude_recent_h: float = 2.0


class IpcConfig(BaseSettings):
    heartbeat_interval_s: float = 1.0
    heartbeat_timeout_s: float = 5.0
    respawn_max_backoff_s: float = 30.0


class UiConfig(BaseSettings):
    theme: str = "dark"
    va_plane_fps: int = 10
    mic_meter_fps: int = 20


class PersistenceConfig(BaseSettings):
    mood_sample_retention_days: int = 30


class PathsConfig(BaseSettings):
    weights_cache: str = "~/.cache/music-mood-ai"
    log_dir: str = "~/.cache/music-mood-ai/logs"


class Settings(BaseSettings):
    """Root settings: env vars + config.toml merged."""
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    spotify_redirect_uri: str = "https://127.0.0.1:8765/callback"
    log_level: str = "INFO"

    paths: PathsConfig = Field(default_factory=PathsConfig)
    face: FaceConfig = Field(default_factory=FaceConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    recommender: RecommenderConfig = Field(default_factory=RecommenderConfig)
    ipc: IpcConfig = Field(default_factory=IpcConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)

    @classmethod
    def load(cls, config_toml_path: str | Path = "config.toml") -> Settings:
        path = Path(config_toml_path)
        toml_data: dict[str, object] = {}
        if path.exists():
            with path.open("rb") as f:
                toml_data = tomllib.load(f)
        return cls.model_validate(toml_data)
