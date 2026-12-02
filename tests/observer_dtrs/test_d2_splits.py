"""Synthetic game manifests exercise the production split/partition mechanisms."""
from copy import deepcopy

import pytest

from werewolf.observer_dtrs.d2_protocol import frozen_protocol
from werewolf.observer_dtrs import splits


@pytest.fixture
def protocol():
    return frozen_protocol()


@pytest.fixture
def manifest(protocol):
    # In-memory controlled metadata, never claimed as an actual D1 publication.
    return {"manifest_digest": protocol.record["dataset_digest"],
        "origins": {"fixture": "synthetic_1500_game_ids"},
        "coverage": {"sample_count": 1500},
        "games": [{"game_id": f"synthetic-{k}-{j:03}", "fold_index": k, "row_count": 1,
                   "pre_count": 1, "sample_ids_digest": "a" * 64} for k in range(5) for j in range(300)]}


def test_all_outer_and_inner_partitions_complete_and_exclusive(protocol, manifest):
    record = splits.build_splits(manifest, protocol)
    for k in range(5):
        games = {g["game_id"] for g in manifest["games"] if g["fold_index"] == k}
        tested = []
        for j in range(5):
            train, test = splits.partition_games(record, tom_fold=k, outer_fold=j)
            assert len(train) == 240 and len(test) == 60
            assert set(train).isdisjoint(test) and set(train) | set(test) == games
            tested.extend(test)
            validated = []
            for h in range(3):
                fit, val = splits.partition_games(record, tom_fold=k, outer_fold=j, inner_fold=h)
                assert len(fit) == 160 and len(val) == 80
                assert set(fit).isdisjoint(val) and set(fit) | set(val) == set(train)
                assert set(fit).isdisjoint(test) and set(val).isdisjoint(test)
                validated.extend(val)
            assert sorted(validated) == sorted(train)
        assert sorted(tested) == sorted(games)
    changed = deepcopy(manifest)
    changed["irrelevant_test_supervision"] = {"Y": [0, 1, 1]}
    assert splits.build_splits(changed, protocol) == record
    assert record["coverage"]["outer_test_appearances_per_game"] == 1


@pytest.mark.parametrize("mode", ("duplicate", "wrong_fold", "wrong_count", "wrong_anchor"))
def test_invalid_source_population_rejected(protocol, manifest, mode):
    m = deepcopy(manifest)
    if mode == "duplicate":
        m["games"][0] = m["games"][1]
    elif mode == "wrong_fold":
        m["games"][0]["fold_index"] = 1
    elif mode == "wrong_count":
        m["games"].pop()
    else:
        m["manifest_digest"] = "0" * 64
    with pytest.raises(ValueError):
        splits.build_splits(m, protocol)
