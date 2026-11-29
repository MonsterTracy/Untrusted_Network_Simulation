"""四态队友条件头、折外联结与现有阈值诊断的合成回归。"""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import fit_observer_dtrs_teammate as study
from tests.observer_dtrs.test_team_event import ATTEMPT, WOLVES, pre_fixture
from werewolf.artifact_io import canonical_json_bytes
from werewolf.observer_dtrs import report_state_probability as probability


def make_rows(game_id, *, single=False, flip=False):
    dead = ("player2", "player4") if single else ()
    supports = {"player4": ("player2",), "player5": ("player1",), "player6": WOLVES}
    if flip:
        supports.update(player5=WOLVES, player6=("player1",))
    pre, _, reports, q = pre_fixture(game_id=game_id, dead=dead, supports=supports)
    q["q"][5][0] += .05
    q["q"][5][1] -= .05
    return list(study.pre_samples(pre, WOLVES, reports, q, attempt_id=ATTEMPT))


def test_four_labels_in_canonical_observer_order_and_single_is_separate():
    rows = make_rows("double")
    assert [row.state4 for row in rows] == [0, 1, 2, 3, 0]
    assert rows[0].successful_empty
    assert [row.state for row in rows] == [0, 1, 2, 2, 0]
    single = make_rows("single", single=True)
    assert [row.state4 for row in single] == [0, 2, 2, 0]
    support = study.four_state_support(single, single=True)
    assert support["states"]["S1"] == {"records": 2, "games": 1}
    assert support["conditional_population"] is None


def test_missing_or_wrong_attempt_cannot_become_e00():
    pre, _, reports, q = pre_fixture()
    reports.pop("report-player3")
    rows = list(study.pre_samples(pre, WOLVES, reports, q, attempt_id="wrong"))
    assert all(row.state4 is None for row in rows)
    assert study.four_state_support(rows)["report_statuses"] == {"missing": 1, "invalid_or_misbound": 4}


def test_training_uses_base_double_game_sizes_before_conditioning():
    first, second = make_rows("a"), make_rows("b", flip=True)
    # A 的条件人口有两种状态，B 只有双命中。保留两个游戏各自完整双狼人群分母。
    other = second[:2] + [second[2]]
    data = study.conditional_data(first + other + make_rows("single", single=True))
    np.testing.assert_allclose(data.weights, [.1, .1, 1 / 6])
    assert data.labels.tolist() == [0, 1, 1]
    assert study.fit_condition(study.CONSTANT, data)["rate"] == pytest.approx((.1 + 1/6) / (.2 + 1/6))


def test_probability_refinement_preserves_frozen_margins_and_interval_boundaries():
    base = np.asarray([(.3, .1, .6, .6, .1 + .6), (.5, .25, .25, .25, .5)])
    joint, pm = study.four_probabilities(base, [.25, .8])
    np.testing.assert_allclose(joint[0], [.3, .1, .45, .15])
    np.testing.assert_allclose(joint[:, 2:].sum(axis=1), base[:, 3])
    np.testing.assert_allclose(joint[:, 1:].sum(axis=1), base[:, 4])
    assert pm.tolist() == pytest.approx([.25, .45])
    thresholds = study.decision.Thresholds.shared(.25, .75)
    base = np.asarray([(.75, .125, .125, .125, .25), (.125, .75, .125, .125, .875)])
    assert study.interval_regions(base, thresholds).tolist() == [["NEG", "NEG", "NEG"], ["NEG", "POS", "POS"]]
    with pytest.raises(ValueError, match="四态概率"):
        study.four_probabilities(base, [1.1, .5])


def test_risk_and_matrix_distinguish_no_support_overlap_and_new_directions():
    rows = make_rows("game")[:2]
    states = np.asarray([row.state4 for row in rows])
    labels = np.asarray([["NEG", "NEG", "BND"], ["NEG", "POS", "POS"]])
    ref = np.asarray([["NEG", "BND", "BND"], ["NEG", "POS", "POS"]])
    pop = study.risk.Population([study.risk.Prediction(row, .1, .8) for row in rows])
    risk = study.risk_report(pop, states, labels)
    assert risk["consistent"] and not risk["all_six_budgets_met"]
    assert risk["events"]["self"]["regions"]["POS"]["risk"] is None
    assert risk["events"]["team"]["regions"]["NEG"]["risk"] is None
    assert risk["events"]["teammate"]["regions"]["NEG"]["risk"] == 0
    assert risk["no_support"] == ["self/POS", "team/NEG"]
    wrong = study.risk_report(pop, states, np.asarray([["NEG", "POS", "POS"], labels[1]]))
    assert wrong["over_budget"] == ["teammate/POS", "team/POS"]
    assert wrong["events"]["teammate"]["regions"]["POS"]["risk"] == .5
    matrix = study.matrix_report(rows, labels, ref)
    assert matrix["active_positions"]["5"] == 1 and matrix["duplicate_set_pres"] == 1
    assert matrix["distinct_teammate_sets_not_in_self_team"]["0"] == 1
    assert matrix["teammate_determinate_beyond_interval"]["NEG"] == {"records": 1, "pres": 1, "games": 1}
    assert matrix["position_pairs"]["teammate/POS|team/POS"]["equal_sets"] == 1


@pytest.fixture
def experiment():
    partitions = {fold: make_rows(f"game-{fold}") + make_rows(f"single-{fold}", single=True) for fold in range(5)}
    outer = {}
    oof = []
    for fold in range(4):
        method = probability.MULTINOMIAL
        outer[str(fold)] = {"selected_method": method, "best_lambda": {method: .1},
                            "selection_folds": [other for other in range(4) if fold != other]}
        for row in partitions[fold]:
            ctx = row.context
            q = (.5, .2, .3) if ctx.wolf_count == 2 else (.5, 0., .5)
            oof.append({**dict(game_id=row.game_id, boundary_id=ctx.boundary_id, observer_id=ctx.observer_id,
                               acting_wolf=ctx.acting_wolf, alive_wolf_ids=ctx.alive_wolf_ids, step_index=ctx.step_index,
                               prefix_digest=ctx.prefix_digest, attempt_id=ATTEMPT, fold=fold, method=method),
                        "lambda": .1, **probability.probability_record(q)})
    n = len(probability.FEATURES)
    e1_model = {"method": probability.MULTINOMIAL, "features": probability.FEATURES,
                "heads": {"state_logits": {"intercept": [-1., .1], "coefficients": [[0., 0.]] * n,
                                           "standardization": {"mean": [0.] * n, "std": [1.] * n}}}}
    return partitions, oof, outer, e1_model


def test_fold_zero_predictions_exclude_its_own_labels_and_keep_archived_e1(experiment):
    partitions, oof, outer, model = experiment
    # 交换留出 Fold 0 的 E10 和 E11。旧 E1 三态及冻结预测仍可联结。
    changed = {**partitions, 0: [replace(row, state4=5 - row.state4)
                                 if row.context.wolf_count == 2 and row.state4 in (2, 3) else row
                                 for row in partitions[0]]}
    fitted, results, predictions, held = study.run_study(partitions, oof, outer, model, study.THRESHOLDS, replicates=32)
    _, modified, modified_predictions, _ = study.run_study(changed, oof, outer, model, study.THRESHOLDS, replicates=32)
    assert results["outer_selection"]["0"] == modified["outer_selection"]["0"]
    assert [p for p in predictions if p["fold"] == 0] == [p for p in modified_predictions if p["fold"] == 0]
    assert len(predictions) == 20 and len(held) == 5
    assert results["oof"]["population"]["conditional_population"]["records"] == 8
    assert results["fold4"]["methods"][study.TOM]["probability"]["overall"]["pm"]["records"] == 5
    assert results["fold4"]["methods"][study.TOM]["probability"]["overall"]["r"]["records"] == 2
    assert results["oof"]["paired_bootstrap"]["tom_conditioned_minus_constant"]["replicates"] == 32
    assert results["oof"]["methods"][study.TOM]["risk"]["consistent"]
    by_pre = {(p["game_id"], p["boundary_id"], p["observer_id"]): p for p in oof}
    for p in predictions:
        source = by_pre[p["game_id"], p["boundary_id"], p["observer_id"]]
        assert p["e1"] == {field: source[field] for field in study.BASE_FIELDS}
        assert all(0 <= row["r"] <= 1 for row in p["methods"].values())
    assert fitted[study.CONTEXT]["features"] == ["day", "pk", "alive"]
    assert fitted[study.TOM]["features"] == list(probability.FEATURES[:10])
    canonical_json_bytes(results)


def test_main_publishes_separately_and_binds_frozen_inputs(experiment, tmp_path, monkeypatch):
    partitions, oof, outer, model = experiment
    anchor = {"publication_digest": "mock"}
    source = SimpleNamespace(manifest_digest=study.e1.E1_MANIFEST_DIGEST, manifest=anchor)
    e1_results = {"fold_populations": {str(fold): study.e1.population(rows) for fold, rows in partitions.items()},
                  "outer_selection": outer}
    files = {"results.json": canonical_json_bytes(e1_results),
             "oof_predictions.jsonl": study.canonical_jsonl_bytes(oof)}
    actual = study.run_study
    monkeypatch.setattr(study, "run_study", lambda *args: actual(*args, replicates=16))
    monkeypatch.setattr(study, "open_artifact_envelope", lambda *args, **kwargs: source)
    monkeypatch.setattr(study, "read_artifact_file", lambda artifact, name: files[name])
    monkeypatch.setattr(study.probability, "load_development_model", lambda _: model)
    monkeypatch.setattr(study.decision, "load_shared_rule",
                        lambda *args, **kwargs: SimpleNamespace(thresholds=study.THRESHOLDS, rule_manifest_digest="e2"))
    monkeypatch.setattr(study.development, "load_development", lambda *args, **kwargs: (partitions, anchor))
    output = tmp_path / "report-state-teammate"
    monkeypatch.setattr(study, "DESTINATION", output)
    study.main([])
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "models.json", "results.json", "oof_predictions.jsonl", "fold4_predictions.jsonl"}
    result = json.loads((output / "results.json").read_text())
    assert result["e1_manifest_digest"] == study.e1.E1_MANIFEST_DIGEST and result["e2_manifest_digest"] == "e2"
    assert result["population_by_fold"]["all"]["single"]["records"] == 20
    with pytest.raises(FileExistsError):
        study.main([])
