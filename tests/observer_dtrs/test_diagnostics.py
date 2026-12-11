"""在现存实现上复核 D2a 诊断的不变量。"""

import pytest

from werewolf.observer_dtrs.d2_protocol import frozen_protocol
from werewolf.observer_dtrs.estimation import TrainingRow, cell_stats, train_edges
from werewolf.observer_dtrs.features import ObserverFeatures
from werewolf.observer_dtrs.splits import game_partition
from werewolf.tom import backbone_execution


def row(game, y, *, sample_id=None, r=.3):
    features = ObserverFeatures(s=r / 2, m=r / 2, r=r, dW=0, phase="discussion", nW=2)
    return TrainingRow(sample_id or game, game, features, y)


def test_record_and_game_equal_are_different_targets():
    rows = [row("large", 1, sample_id=f"large-{i}") for i in range(9)] + [row("small", 0)]
    record = cell_stats(rows, dict.fromkeys((r.sample_id for r in rows), 1))
    weights = {r.sample_id: 1 / 9 if r.game_id == "large" else 1 for r in rows}
    game = cell_stats(rows, weights)
    assert record.positive_mass / record.mass == pytest.approx(.9)
    assert game.positive_mass / game.mass == pytest.approx(.5)
    assert game.kish_games == pytest.approx(2)
    # 子组继续使用整局权重，不按子组内的记录数重新加权。
    sub = cell_stats([rows[0], rows[-1]], weights)
    assert sub.positive_mass / sub.mass == pytest.approx(.1)


def test_weighted_quantile_is_left_inverse_and_tie_stable():
    histogram = frozen_protocol().record["histogram"]
    rows = [row(f"g-{i}", 0, r=.2 if i < 10 else .5 if i < 20 else .8) for i in range(40)]
    mass = {.2: 2, .5: 1, .8: .5}
    weights = {r.sample_id: mass[r.features.r] for r in rows}
    uniform = dict.fromkeys(weights, 1)
    assert train_edges(rows, uniform, 2, histogram) == (.5,)
    assert train_edges(rows, weights, 2, histogram) == (.2,)
    assert train_edges(rows[::-1], weights, 4, histogram) == (.2, .5)
    assert train_edges([], {}, 2, histogram) == ()


def test_hash_preview_is_order_independent_balanced_and_parent_specific():
    games = [f"g-{i}" for i in range(300)]
    args = dict(protocol=frozen_protocol(), tom_fold=2)
    outer = game_partition(games, folds=5, **args)
    assert outer == game_partition(reversed(games), folds=5, **args)
    assert [sum(x == j for x in outer.values()) for j in range(5)] == [60] * 5
    inner = game_partition(games, folds=3, parent_outer=0, **args)
    assert inner != game_partition(games, folds=3, parent_outer=1, **args)


def test_historical_provenance_field_is_a_numeric_rng_input(monkeypatch):
    observed = []
    monkeypatch.setattr(backbone_execution.random, "seed", observed.append)
    monkeypatch.setattr(backbone_execution.np.random, "seed", lambda _: None)
    monkeypatch.setattr(backbone_execution.torch, "manual_seed", lambda _: None)
    monkeypatch.setattr(backbone_execution.torch.cuda, "is_available", lambda: False)
    binding = {"architecture": "qwen3", "fold": 0,
               "protocol_seed": 8223107198166168390,
               "study": "f4ff88373da25caf21e8bc608fd049eba8cc378e886fb28a0ef0646d1a21907a",
               "version": "backbone_training_rng_v1"}
    backbone_execution._reset_rng({"training_rng": binding})
    backbone_execution._reset_rng({"training_rng": dict(reversed(list(binding.items())))})
    backbone_execution._reset_rng({"training_rng": {**binding, "study": "0" * 64}})
    assert observed[:2] == [3981651915, 3981651915]
    assert len(observed) == 3 and observed[2] != observed[0]
