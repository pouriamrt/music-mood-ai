from __future__ import annotations

import pytest

from music_mood_ai.decision.genre_mood import (
    GENRE_MOOD,
    NEUTRAL_MOOD,
    aggregate_mood,
    genre_to_mood,
)


def test_all_mood_coords_in_unit_square() -> None:
    for genre, (v, a) in GENRE_MOOD.items():
        assert -1.0 <= v <= 1.0, f"{genre} valence out of range: {v}"
        assert -1.0 <= a <= 1.0, f"{genre} arousal out of range: {a}"


def test_genre_to_mood_exact_match() -> None:
    assert genre_to_mood("metal") == GENRE_MOOD["metal"]
    assert genre_to_mood("jazz") == GENRE_MOOD["jazz"]


def test_genre_to_mood_substring_match_resolves_subgenres() -> None:
    """Spotify uses fine-grained tags like 'indietronica', 'tropical house'.
    Substring matching is what makes the mapping useful at all."""
    assert genre_to_mood("indietronica") == GENRE_MOOD["indie"]
    assert genre_to_mood("tropical house") == GENRE_MOOD["house"]
    assert genre_to_mood("melodic death metal") == GENRE_MOOD["death metal"]


def test_genre_to_mood_longest_substring_wins() -> None:
    """'death metal' must beat 'metal' for 'melodic death metal'."""
    death_metal = GENRE_MOOD["death metal"]
    plain_metal = GENRE_MOOD["metal"]
    assert genre_to_mood("melodic death metal") == death_metal
    assert genre_to_mood("melodic death metal") != plain_metal


def test_genre_to_mood_case_insensitive() -> None:
    assert genre_to_mood("METAL") == GENRE_MOOD["metal"]
    assert genre_to_mood("Indie Pop") == GENRE_MOOD["indie pop"]


def test_genre_to_mood_returns_none_for_unknown() -> None:
    assert genre_to_mood("vapor twitch") is None
    assert genre_to_mood("") is None


def test_aggregate_mood_averages_matched_only() -> None:
    """Unmatched genres should NOT pull aggregation toward neutral."""
    metal_v, metal_a = GENRE_MOOD["metal"]
    out = aggregate_mood(["metal", "vapor twitch", "completely unknown"])
    assert out == pytest.approx((metal_v, metal_a), abs=1e-6)


def test_aggregate_mood_neutral_when_no_matches() -> None:
    assert aggregate_mood(["vapor twitch", "fartcore"]) == NEUTRAL_MOOD
    assert aggregate_mood([]) == NEUTRAL_MOOD


def test_aggregate_mood_blends_two_genres() -> None:
    metal_v, metal_a = GENRE_MOOD["metal"]
    jazz_v, jazz_a = GENRE_MOOD["jazz"]
    out = aggregate_mood(["metal", "jazz"])
    assert out[0] == pytest.approx((metal_v + jazz_v) / 2, abs=1e-6)
    assert out[1] == pytest.approx((metal_a + jazz_a) / 2, abs=1e-6)


def test_quadrant_sanity_metal_high_arousal_negative_valence() -> None:
    v, a = GENRE_MOOD["metal"]
    assert v < 0 and a > 0.5


def test_quadrant_sanity_ambient_low_arousal_positive_valence() -> None:
    v, a = GENRE_MOOD["ambient"]
    assert v > 0 and a < -0.3
