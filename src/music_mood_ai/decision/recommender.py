from __future__ import annotations

from music_mood_ai.ipc.messages import DecisionReason, FusedMood, TrackDecision


def _to_spotify_scale(internal: float) -> float:
    """Map [-1, +1] to Spotify [0, 1] with clamping."""
    return max(0.0, min(1.0, (internal + 1.0) / 2.0))


def _tempo_from_energy(energy: float) -> float:
    """Linear interpolation 70 BPM at energy=0 to 140 BPM at energy=1."""
    return 70.0 + 70.0 * energy


def _format_why(
    reason: DecisionReason,
    fused: FusedMood,
    prior_fused: FusedMood | None,
    target_valence: float,
    target_energy: float,
    seed_artists: list[str],
    seed_tracks: list[str],
) -> str:
    seed_str = ", ".join(seed_artists) if seed_artists else "(no artist seeds)"
    if reason == "cold_start":
        return (
            f"Starting from a cold start: detected mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Targeting Spotify (v={target_valence:.2f}, "
            f"e={target_energy:.2f}) seeded from your top artists [{seed_str}]."
        )
    if reason == "sustained_shift" and prior_fused is not None:
        dv = fused.valence - prior_fused.valence
        da = fused.arousal - prior_fused.arousal
        return (
            f"Switched because your valence shifted {dv:+.2f} and arousal {da:+.2f}. "
            f"Targeting Spotify (v={target_valence:.2f}, e={target_energy:.2f}) "
            f"seeded from [{seed_str}]."
        )
    if reason == "user_skip":
        return (
            f"You skipped — picking next based on current mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    if reason == "track_finished":
        return (
            f"Previous track finished. Picking next based on mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    if reason == "user_lock_release":
        return (
            f"Lock released — resuming auto-DJ at current mood (v={fused.valence:+.2f}, "
            f"a={fused.arousal:+.2f}). Seeded from [{seed_str}]."
        )
    return f"Decision reason: {reason}"


def build_decision(
    *,
    reason: DecisionReason,
    fused: FusedMood,
    prior_fused: FusedMood | None,
    seed_artists: list[str],
    seed_tracks: list[str],
    seed_artists_cap: int = 2,
    seed_tracks_cap: int = 1,
) -> TrackDecision:
    target_valence = _to_spotify_scale(fused.valence)
    target_energy = _to_spotify_scale(fused.arousal)
    target_tempo = _tempo_from_energy(target_energy)
    artists = seed_artists[:seed_artists_cap]
    tracks = seed_tracks[:seed_tracks_cap]
    why = _format_why(reason, fused, prior_fused, target_valence, target_energy, artists, tracks)
    return TrackDecision(
        reason=reason,
        target_valence=target_valence,
        target_energy=target_energy,
        target_tempo=target_tempo,
        seed_artists=artists,
        seed_tracks=tracks,
        why=why,
    )
