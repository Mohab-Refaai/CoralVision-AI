"""Tests for src.data.class_mapping (synthetic masks + the real id2label.json when present)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data import class_mapping as cm

ID2LABEL = Path(__file__).resolve().parents[1] / "data/raw/coralscapesV2/id2label.json"


def test_groups_are_disjoint_and_cover_1_to_95() -> None:
    groups = list(cm.STATE_GROUPS.values()) + [cm.NON_CORAL]
    assert sum(len(g) for g in groups) == 95
    assert frozenset().union(*groups) == frozenset(range(1, 96))


def test_group_sizes() -> None:
    assert (len(cm.CORAL_ALIVE), len(cm.CORAL_BLEACHED), len(cm.CORAL_DEAD),
            len(cm.CORAL_ALGAE_COVERED), len(cm.NON_CORAL)) == (25, 19, 20, 7, 24)


def test_lut_ignore_policy() -> None:
    lut = cm.build_binary_lut(["alive", "bleached"])
    mask = np.array([[0, 2, 3, 4], [5, 14, 96, 255]], dtype=np.uint8)
    out = cm.to_binary(mask, lut)
    np.testing.assert_array_equal(out, [[255, 1, 1, 0], [0, 0, 255, 255]])


def test_lut_background_policy_and_dead() -> None:
    lut = cm.build_binary_lut(["alive", "dead"], unlabeled_policy="background")
    out = cm.to_binary(np.array([0, 3, 4], dtype=np.uint8), lut)
    np.testing.assert_array_equal(out, [0, 0, 1])


def test_bad_inputs() -> None:
    with pytest.raises(ValueError):
        cm.coral_ids([])
    with pytest.raises(ValueError):
        cm.coral_ids(["healthy"])
    with pytest.raises(TypeError):
        cm.to_binary(np.zeros(3, dtype=np.int32), cm.build_binary_lut(["alive"]))


@pytest.mark.skipif(not ID2LABEL.exists(), reason="dataset metadata not downloaded")
def test_names_match_groups() -> None:
    names = {int(k): v for k, v in json.loads(ID2LABEL.read_text()).items()}
    assert sorted(names) == list(range(1, 96))
    for i in cm.CORAL_BLEACHED:
        assert names[i].endswith("bleached"), names[i]
    for i in cm.CORAL_DEAD:
        assert names[i].endswith("dead") and "clam" not in names[i], names[i]
    for i in cm.CORAL_ALGAE_COVERED:
        assert names[i].startswith("algae covered") and names[i] != "algae covered substrate"
    for i in cm.CORAL_ALIVE:
        assert not names[i].endswith(("bleached", "dead")), names[i]
