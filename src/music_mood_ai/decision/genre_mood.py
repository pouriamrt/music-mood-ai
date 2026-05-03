"""Genre → (valence, arousal) mapping for the post-deprecation recommender.

Spotify deprecated ``/v1/recommendations`` and ``/v1/audio-features`` for
new apps on 2024-11-27. Without per-track audio features we can't match
mood directly from Spotify metadata, but the artist endpoint still
returns a list of genre tags. This module maps those tags to Russell's
circumplex coordinates so we can score a track's mood as the mean of its
artists' genre vectors.

Coordinates are in ``[-1, +1]`` for both axes:
  - ``valence``: -1 = sad / negative, +1 = happy / positive
  - ``arousal``: -1 = calm / low-energy, +1 = energetic / high-energy

The mapping is hand-tuned from the music-IR literature (Russell 1980,
Saari & Eerola 2014) and Spotify's own pre-deprecation feature
distributions per micro-genre. It deliberately uses **substring** matching
rather than exact match because Spotify's genre tags are extremely
fine-grained ("indietronica", "tropical house", "vapor twitch") — exact
matching would miss almost every real track.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

GENRE_MOOD: Final[dict[str, tuple[float, float]]] = {
    # high arousal, high valence (energetic + positive)
    "edm": (0.4, 0.8),
    "dance pop": (0.7, 0.7),
    "dance": (0.5, 0.7),
    "electropop": (0.5, 0.6),
    "synthpop": (0.5, 0.5),
    "synth-pop": (0.5, 0.5),
    "synth pop": (0.5, 0.5),
    "house": (0.5, 0.6),
    "techno": (0.3, 0.7),
    "trance": (0.4, 0.7),
    "drum and bass": (0.3, 0.8),
    "dubstep": (0.0, 0.8),
    "future bass": (0.4, 0.7),
    "hardstyle": (0.0, 0.9),
    "uk garage": (0.4, 0.6),
    "disco": (0.7, 0.7),
    "funk": (0.7, 0.6),
    "pop": (0.6, 0.5),
    "pop rock": (0.5, 0.6),
    "power pop": (0.6, 0.6),
    "k-pop": (0.6, 0.6),
    "j-pop": (0.6, 0.5),
    "punk": (0.2, 0.7),
    "pop punk": (0.4, 0.7),
    "ska": (0.6, 0.7),
    "salsa": (0.7, 0.7),
    "reggaeton": (0.5, 0.6),
    "latin": (0.5, 0.5),
    "afrobeats": (0.7, 0.6),
    "bollywood": (0.6, 0.6),

    # high arousal, low valence (energetic + negative)
    "death metal": (-0.5, 0.8),
    "black metal": (-0.6, 0.8),
    "metalcore": (-0.4, 0.8),
    "deathcore": (-0.5, 0.9),
    "post-hardcore": (-0.2, 0.7),
    "hardcore": (-0.3, 0.8),
    "metal": (-0.3, 0.7),
    "alternative metal": (-0.2, 0.7),
    "nu metal": (-0.2, 0.7),
    "thrash": (-0.4, 0.8),
    "industrial": (-0.3, 0.6),
    "grunge": (-0.2, 0.6),
    "trap": (-0.1, 0.6),
    "drill": (-0.2, 0.6),

    # low arousal, high valence (calm + positive)
    "lo-fi": (0.3, -0.5),
    "lofi": (0.3, -0.5),
    "chill": (0.4, -0.4),
    "ambient": (0.2, -0.6),
    "downtempo": (0.2, -0.4),
    "bossa nova": (0.5, -0.3),
    "smooth jazz": (0.4, -0.4),
    "neo soul": (0.4, -0.1),
    "soul": (0.4, -0.1),
    "r&b": (0.3, 0.0),
    "acoustic": (0.3, -0.4),
    "singer-songwriter": (0.1, -0.3),
    "folk": (0.3, -0.3),
    "soft rock": (0.3, -0.1),
    "easy listening": (0.4, -0.5),

    # low arousal, low valence (calm + negative)
    "sad": (-0.5, -0.4),
    "blues": (-0.3, -0.2),
    "shoegaze": (-0.2, -0.2),
    "dream pop": (0.0, -0.2),
    "emo": (-0.4, 0.0),
    "post-rock": (-0.1, 0.1),
    "neoclassical": (-0.1, -0.4),
    "classical": (0.0, -0.3),
    "piano": (0.1, -0.4),
    "ambient pop": (0.1, -0.4),

    # mid (neutral / spread) — these get smaller magnitudes intentionally
    # so they don't dominate when more specific tags also match
    "indie rock": (0.1, 0.4),
    "alternative rock": (0.1, 0.5),
    "alt rock": (0.1, 0.5),
    "indie pop": (0.3, 0.3),
    "indie": (0.1, 0.3),
    "permanent wave": (0.2, 0.4),
    "new wave": (0.3, 0.5),
    "post-punk": (-0.1, 0.5),
    "art rock": (0.0, 0.4),
    "progressive rock": (0.0, 0.4),
    "psychedelic rock": (0.1, 0.4),
    "garage rock": (0.2, 0.6),
    "math rock": (0.0, 0.5),
    "classic rock": (0.2, 0.5),
    "rock": (0.2, 0.5),
    "hip hop": (0.2, 0.5),
    "hip-hop": (0.2, 0.5),
    "rap": (0.1, 0.5),
    "jazz": (0.3, -0.1),
    "country": (0.4, 0.2),
    "americana": (0.3, 0.0),
    "electronic": (0.2, 0.4),
    "synthwave": (0.2, 0.4),
    "vaporwave": (0.0, -0.3),
}

NEUTRAL_MOOD: Final[tuple[float, float]] = (0.0, 0.0)

# Pre-sorted longest-first so substring matching can short-circuit on the
# first hit instead of building+sorting a list of all matches per call.
# Recomputed only if GENRE_MOOD is mutated at runtime (it isn't).
_SORTED_ENTRIES: Final[tuple[tuple[str, tuple[float, float]], ...]] = tuple(
    sorted(GENRE_MOOD.items(), key=lambda kv: len(kv[0]), reverse=True)
)


@lru_cache(maxsize=2048)
def genre_to_mood(genre: str) -> tuple[float, float] | None:
    """Return the (v, a) for a single Spotify genre tag.

    Uses substring matching so e.g. ``"indietronica"`` resolves via the
    ``"indie"`` entry. Longest matching key wins.
    """
    needle = genre.lower()
    for key, mood in _SORTED_ENTRIES:
        if key in needle:
            return mood
    return None


def aggregate_mood(genres: list[str]) -> tuple[float, float]:
    """Average the (v, a) vectors of all matched genres.

    Returns ``(0.0, 0.0)`` (neutral) when no genres match. Unmatched
    genres are ignored rather than counted as neutral, otherwise a track
    with one ``"metal"`` artist and one ``"vapor twitch"`` artist would be
    pulled toward neutral by the unmatched tag.

    Note: Prefer :func:`aggregate_mood_known` for ranking, since callers
    usually need to distinguish "genuinely neutral" from "no information".
    """
    mood, _, _ = aggregate_mood_known(genres)
    return mood


def aggregate_mood_known(
    genres: list[str],
) -> tuple[tuple[float, float], bool, list[str]]:
    """Aggregate mood plus the subset of input ``genres`` that actually matched.

    The "matched" list lets the UI's "why" panel show only the genre tags
    that influenced the mood score — without it, the panel was showing
    every artist genre including the unmatched ones, which is misleading.
    Tracks whose artists have *no* genres in our dictionary silently
    default to ``(0, 0)`` under the old aggregator; the ``known`` flag
    lets the ranker filter unknowns out of the candidate pool entirely.
    """
    matched: list[tuple[tuple[float, float], str]] = [
        (m, g) for g in genres if (m := genre_to_mood(g)) is not None
    ]
    if not matched:
        return NEUTRAL_MOOD, False, []
    avg_v = sum(m[0][0] for m in matched) / len(matched)
    avg_a = sum(m[0][1] for m in matched) / len(matched)
    return (avg_v, avg_a), True, [g for _, g in matched]
