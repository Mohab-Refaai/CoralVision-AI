"""Mapping from the 95 CoralscapesV2 fine-grained classes to the binary coral task.

Class ids and names come from the dataset's own ``id2label.json`` (revision
7adf51d7a4e9e62c0f8913977f17d5fc3a0e38a4). Every coral-related id is assigned to
exactly one *state* group below; ``build_binary_lut`` turns a selection of states
into a 256-entry lookup table that converts a uint8 label mask into a binary mask.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

# Coral taxa / morphotypes in a living state (healthy tissue).
# Includes hydrozoan fire coral (millepora), black coral (cirrhipathes) and soft corals.
CORAL_ALIVE: frozenset[int] = frozenset({
    2,   # acropora alive
    15,  # brain coral alive
    18,  # branching coral alive
    21,  # cirrhipathes (black coral)
    26,  # fungiidae alive
    29,  # galaxea alive
    33,  # goniopora alive
    35,  # hard coral alive
    41,  # leather coral alive
    42,  # lobophylliidae alive
    45,  # massive alive
    48,  # meandering coral alive
    51,  # millepora
    54,  # nephtheidae alive
    56,  # other coral alive
    59,  # pavona alive
    62,  # pocillopora alive
    65,  # porites alive
    73,  # seriatopora alive
    76,  # soft coral (malacalcyonacea) alive
    79,  # stylophora alive
    82,  # table acropora alive
    85,  # thin plate/encrusting coral alive
    91,  # turbinaria
    95,  # xeniidae alive
})

# Bleached coral: tissue still present but pale/white.
CORAL_BLEACHED: frozenset[int] = frozenset({
    3, 16, 19, 27, 30, 36, 43, 46, 49, 52, 57, 60, 63, 66, 74, 77, 80, 83, 86,
})

# Dead coral skeleton still identifiable as coral.
CORAL_DEAD: frozenset[int] = frozenset({
    4, 17, 20, 28, 31, 34, 37, 44, 47, 50, 53, 58, 61, 64, 67, 75, 81, 84, 87, 92,
})

# Coral skeleton overgrown by algae (legacy 39-class mapping: "algae covered substrate").
CORAL_ALGAE_COVERED: frozenset[int] = frozenset({5, 6, 7, 8, 9, 10, 12})

STATE_GROUPS: Mapping[str, frozenset[int]] = {
    "alive": CORAL_ALIVE,
    "bleached": CORAL_BLEACHED,
    "dead": CORAL_DEAD,
    "algae_covered": CORAL_ALGAE_COVERED,
}

# Non-coral classes (everything else in 1..95).
NON_CORAL: frozenset[int] = frozenset(range(1, 96)) - frozenset().union(*STATE_GROUPS.values())


def coral_ids(states: Iterable[str]) -> frozenset[int]:
    """Return the union of class ids for the requested coral states.

    Raises:
        ValueError: if an unknown state name is given or no state is selected.
    """
    states = list(states)
    if not states:
        raise ValueError("at least one coral state must be selected")
    unknown = set(states) - set(STATE_GROUPS)
    if unknown:
        raise ValueError(f"unknown coral states {sorted(unknown)}; allowed {sorted(STATE_GROUPS)}")
    return frozenset().union(*(STATE_GROUPS[s] for s in states))


def build_binary_lut(
    states: Iterable[str],
    unlabeled_id: int = 0,
    unlabeled_policy: str = "ignore",
    ignore_index: int = 255,
) -> np.ndarray:
    """Build a uint8 lookup table: fine class id -> {0, 1, ignore_index}.

    Ids outside 0..95 map to ``ignore_index`` so that unexpected values never
    silently become background.
    """
    if unlabeled_policy not in ("ignore", "background"):
        raise ValueError("unlabeled_policy must be 'ignore' or 'background'")
    lut = np.full(256, ignore_index, dtype=np.uint8)
    lut[1:96] = 0
    lut[list(coral_ids(states))] = 1
    lut[unlabeled_id] = ignore_index if unlabeled_policy == "ignore" else 0
    return lut


def to_binary(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a lookup table from :func:`build_binary_lut` to a uint8 label mask."""
    if mask.dtype != np.uint8:
        raise TypeError(f"expected uint8 label mask, got {mask.dtype}")
    return lut[mask]
