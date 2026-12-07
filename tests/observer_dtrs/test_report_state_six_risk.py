"""六向共享切点的独立穷举、封存联结与区域迁移回归。"""

import json
from itertools import product
import random
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import analyze_observer_dtrs_six_risk as study
from tests.observer_dtrs.test_teammate_report_state import make_rows
from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, publish_artifact
from werewolf.observer_dtrs import matrix_planner, report_state_decision as decision
from werewolf.observer_dtrs.report_state_probability import probability_record


def exhaustive(probabilities, states, weights):
    """直接枚举每个 beta/alpha 对并逐行重算六项条件风险。"""
    grid = {0., 1., *probabilities.flatten()}
    candidates = []
    for beta, alpha in product(grid, repeat=2):
        if 2 * beta >= alpha:
            continue
        masses = []
        for column in range(3):
            for is_neg in (True, False):
                mass, errors = 0, 0
                for values, state, weight in zip(probabilities, states, weights, strict=True):
                    selected = values[column] <= beta if is_neg else values[column] >= alpha
                    if selected:
                        hit = (state in (2, 3), state in (1, 3), state != 0)[column]
                        mass += weight
                        errors += weight * (hit == is_neg)
                if mass and errors * 10 <= mass:
                    masses.append(mass)
        if len(masses) == 6:
            candidates.append((-sum(masses), beta, -alpha))
    if not candidates:
        return None, 0
    _, beta, neg_alpha = min(candidates)
    return (beta, -neg_alpha), len(candidates)


def test_linear_pairing_matches_independent_exhaustive_search():
    rng = random.Random(1159)
    for _ in range(60):
        size = rng.randrange(2, 11)
        rows = []
        for _ in range(size):
            a, b, c = sorted(rng.choices(range(9), k=3))
            rows.append(((8 - b) / 8, (b - a + 8 - c) / 8, (8 - a) / 8))
        probabilities = np.asarray(rows)
        states = np.asarray(rng.choices(range(4), k=size))
        weights = rng.choices((1, 2, 4, 8), k=size)
        expected, pairs = exhaustive(probabilities, states, weights)
        rule, details, _ = study.select_shared(probabilities, states, weights)
        assert (None if rule is None else (rule.beta_s, rule.alpha_s)) == expected
        assert details["compatible_pairs"] == pairs


@pytest.mark.parametrize(("miss", "hit", "expected"), (
    ((.1, .05, .125), (.375, .3125, .45), (.125, .3125)),
    ((0., 0., 0.), (1., 1., 1.), (0., 1.)),
))
def test_domain_includes_both_sides_of_half_and_endpoints(miss, hit, expected):
    rule, result, cuts = study.select_shared(np.asarray([miss, hit]), np.asarray([0, 3]), [1, 1])
    assert (rule.beta_s, rule.alpha_s) == expected
    assert result["optimized_mean_coverage"] == 1 and result["compatible_pairs"] >= 1
    assert rule.beta_s in cuts["NEG"] and rule.alpha_s in cuts["POS"]


def test_tied_probability_block_and_exact_budget_tie():
    probabilities = np.asarray([[.20] * 3, [.5] * 3, [.75] * 3])
    rule, result, _ = study.select_shared(probabilities, np.asarray([0, 0, 3]), [9, 1, 9])
    assert (rule.beta_s, rule.alpha_s) == (.20, .5)
    assert result["selected"]["POS"]["mass"] == dict.fromkeys(study.teammate.EVENTS, 10)
    assert result["selected"]["POS"]["errors"] == dict.fromkeys(study.teammate.EVENTS, 1)


def test_infeasibility_reports_direction_and_threshold_order(monkeypatch):
    _, result, _ = study.select_shared(np.asarray([[.5] * 3]), np.asarray([0]), [1])
    assert result["reason"] == "direction_infeasible"
    assert result["directions"]["POS"]["event_failures"] == dict.fromkeys(study.teammate.EVENTS, "risk_budget_unmet")

    def blocks(*args):
        yield "NEG", [study.e2.Cut(.7, (1, 1, 1), (0, 0, 0))]
        yield "POS", [study.e2.Cut(.7, (1, 1, 1), (0, 0, 0))]

    monkeypatch.setattr(study, "shared_cuts", blocks)
    rule, result, _ = study.select_shared(None, None, [1])
    assert rule is None and result["reason"] == "no_ordered_pair"
    assert result["order_conflict"] == {"min_feasible_beta": .7, "max_feasible_alpha": .7}


def forecast_records(rows, fold, *, held=False):
    for row in rows:
        ctx = row.context
        ps, pm = (float(row.state4 >= 2), float(row.state4 % 2 == 1)) if not held else (.4, .4)
        # Holdout 概率使用同一封存格式，构造有效但评分明显不同的预测。
        pT = .8 if held else float(row.state4 != 0)
        e1 = probability_record((1 - pT, pT - ps, ps))
        yield {"game_id": row.game_id, "boundary_id": ctx.boundary_id, "observer_id": ctx.observer_id,
               "fold": fold, "attempt_id": row.attempt_id, "prefix_digest": ctx.prefix_digest,
               "step_index": ctx.step_index, "acting_wolf": ctx.acting_wolf, "alive_wolf_ids": ctx.alive_wolf_ids,
               "e1": e1, "methods": {study.teammate.TOM: {"pm": pm}}}


def test_archive_binding_and_actual_both_negative_team_positive():
    rows = make_rows("game")
    archive = list(forecast_records(rows, 0, held=True))
    scope = study.match_predictions({0: rows}, (0,), archive)
    historical = SimpleNamespace(beta_s=.4, alpha_s=.8, to_record=lambda: {"beta": .4, "alpha": .8})
    report = study.evaluate_scope(*scope, historical)
    assert report["shared_six_risk"]["risk"]["joint_regions"] == {"NEG/NEG/POS": 5}
    assert not report["shared_six_risk"]["risk"]["consistent"]
    assert report["shared_six_risk"]["both_negative_team_positive_commitment_conflict"]["records"] == 5
    assert report["frozen"]["risk"]["events"]["team"]["regions"]["NEG"]["risk"] is None
    for grid in report["frozen_to_shared_migration"].values():
        assert sum(cell["records"] for cells in grid.values() for cell in cells.values()) == 5
        assert sum(cell["game_equal_mass"] for cells in grid.values() for cell in cells.values()) == pytest.approx(1)
    assert study.evaluate_scope(*scope, None)["frozen_to_shared_migration"] is None
    with pytest.raises(ValueError, match="身份不匹配"):
        study.match_predictions({0: rows}, (0,), [{**archive[0], "fold": 4}, *archive[1:]])


def test_main_uses_sealed_predictions_and_keeps_holdout_out_of_selection(tmp_path, monkeypatch):
    partitions = {fold: make_rows(f"game-{fold}") for fold in range(5)}
    anchor = {"publication_digest": "mock-development"}
    oof = [record for fold in range(4) for record in forecast_records(partitions[fold], fold)]
    held = list(forecast_records(partitions[4], 4, held=True))
    root = tmp_path / "report-state-teammate"
    artifact = publish_artifact(root, manifest_fields={
        "artifact_type": study.teammate.ARTIFACT_TYPE, "schema_version": study.teammate.ARTIFACT_TYPE,
        "artifact_identity": root.name, **anchor,
    }, files={
        "models.json": canonical_json_bytes({study.teammate.TOM: {"lambda": .0001}}),
        "oof_predictions.jsonl": canonical_jsonl_bytes(oof),
        "fold4_predictions.jsonl": canonical_jsonl_bytes(held),
    })
    monkeypatch.setattr(study.teammate, "DESTINATION", root)
    monkeypatch.setattr(study, "TEAMMATE_DIGEST", artifact.manifest_digest)
    monkeypatch.setattr(study.e2.development, "load_development", lambda *args, **kwargs: (partitions, anchor))
    monkeypatch.setattr(study, "EXPECTED", {"oof": {"games": 4, "pres": 4, "records": 20},
                                          "fold4": {"games": 1, "pres": 1, "records": 5}})
    output = tmp_path / "report-state-six-risk"
    monkeypatch.setattr(study, "DESTINATION", output)
    study.main([])
    results = json.loads((output / "results.json").read_text())
    assert results["selection"]["thresholds"] == {"beta": 0., "alpha": 1.}
    assert results["oof"]["shared_six_risk"]["mean_coverage"] == 1
    assert results["fold4"]["shared_six_risk"]["mean_coverage"] == 0
    assert results["teammate_manifest_digest"] == artifact.manifest_digest
    assert json.loads((output / "feasible_cuts.json").read_text()) == {"NEG": [0.], "POS": [1.]}
    with pytest.raises(FileExistsError):
        study.main([])


def test_T01_strict_double_wolf_domain_and_endpoint_witness():
    beta, alpha = .25, .5
    assert decision.label_conflicts([[
        decision.NEG if p <= beta else decision.POS if p >= alpha else decision.BND
        for p in (beta, beta, 2 * beta)
    ]])[0].tolist() == [True]
    assert decision.RiskPoint(2, beta, np.nextafter(alpha, 1.).item())
    with pytest.raises(ValueError, match=r"2\*beta"):
        decision.RiskPoint(2, beta, alpha)
    with pytest.raises(ValueError):
        study.SharedThresholds(beta, alpha)
    assert study.pair_points(2, [(beta, 1, 0.)], [(alpha, 1, 0.)]) == (None, 0)


def test_T02_union_and_label_order_are_independent():
    labels = [["NEG", "NEG", "POS"], ["POS", "BND", "NEG"], ["NEG", "POS", "POS"]]
    union, order = decision.label_conflicts(labels)
    assert union.tolist() == [True, False, False]
    assert order.tolist() == [False, True, False]


LINEAGE = {"e1_manifest_digest": "e1", "teammate_manifest_digest": "mate", "capsule_digest": "capsule"}


def selection_fixture(path, *, extra_files=None, status="SELECTED"):
    def serialize(point):
        return {"status": status, "rule": {**point.to_record(), "alpha_hex": point.alpha.hex(),
                 "beta_hex": None if point.beta is None else point.beta.hex(), "neg_risk": None,
                 "neg_support_games": 0, "neg_coverage": 0.}}

    record = {"status": status, "dual": serialize(decision.RiskPoint(2, .1, .4)),
              "single": serialize(decision.RiskPoint(1, .65, .8))}
    return publish_artifact(path, manifest_fields={
        "artifact_type": decision.SELECTION_TYPE, "schema_version": decision.SELECTION_TYPE,
        "artifact_identity": path.name, "selection_folds": [0, 1, 2, 3], **LINEAGE,
    }, files={"selection.json": canonical_json_bytes(record), **(extra_files or {})})


def test_T03_same_side_allowed_and_round_trips_online(tmp_path):
    root = tmp_path / decision.SELECTION_TYPE
    artifact = selection_fixture(root)
    points = matrix_planner.epoch35_thresholds(root, expected_digest=artifact.manifest_digest,
                                             e1_digest="e1", teammate_digest="mate", capsule_digest="capsule")
    assert points == (decision.RiskPoint(2, .1, .4), decision.RiskPoint(1, .65, .8))
    assert points[0].region(.4) == decision.POS
    assert points[1].region(.65) == decision.NEG


def test_T04_single_disabled_zero_and_absolute_premise():
    point = decision.RiskPoint(1, None, .8, neg_enabled=False)
    assert point.region(0.) == decision.BND and point.region(.8) == decision.POS
    with pytest.raises(ValueError, match="null"):
        decision.RiskPoint(1, 0., .8, neg_enabled=False)
    records = decision.pre_regions({"seat": {"ps": 0.}}, point, alive_wolves=("wolf",), day=2)
    assert records == {
        ("seat", ("wolf",), 2, "Self"): {"region": "BND", "counted": True, "direct_permission": False},
        ("seat", ("wolf",), 2, "Mate"): {"region": "N/A", "counted": False, "direct_permission": False},
        ("seat", ("wolf",), 2, "Team"): {"region": "BND", "counted": False, "direct_permission": False},
    }


def formal_rows(probabilities, truth, *, fold=lambda i: i % 4):
    return [(f"g{i:03}", "pre", "seat", fold(i), [p], [y])
            for i, (p, y) in enumerate(zip(probabilities, truth, strict=True))]


def test_T05_support_boundary_and_zero_bootstrap_accounting():
    pop = study.RiskPopulation(formal_rows([.1] * 100, [True] * 10 + [False] * 90), 1, 0)
    pop.weights[:] = 1
    pop.weights_float[:] = 1
    assert study.direction_search(pop, decision.NEG, np.asarray([.1]))[0] == [(.1, 100, .1)]
    report = pop.direction_report(0, decision.NEG, .1)
    assert report["exact_risk"] == "1/10"
    assert report["u80"] == report["u95"] == .10
    assert [f["support_games"] for f in report["folds"]] == [25] * 4
    assert not report["zero_support_fold_flag"]

    few = study.RiskPopulation(formal_rows([.1] * 99 + [.2], [False] * 100), 1, 0)
    assert study.direction_search(few, decision.NEG, np.asarray([.1]))[0] == []
    small = study.RiskPopulation(formal_rows([.1, .9], [False, False]), 1, 0)
    small.weights[:, 0] = 0
    small.weights[:8000, 0] = 1
    small.weights_float[:] = small.weights
    sparse = small.direction_report(0, decision.NEG, .1)
    assert sparse["u80"] == 0 and sparse["u95"] == 1
    assert sparse["ci95"] == [0, 1] and sparse["zero_support_replicates"] == 2000
    assert sparse["zero_support_fraction"] == .2 and sparse["zero_support_fold_flag"]
    assert [f["support_games"] for f in sparse["folds"]] == [1, 0, 0, 0]
    assert small.direction_report(0, decision.NEG, 0.)["risk"] is None


def test_T06_complete_endpoint_search_and_exact_pair_order():
    pop = study.RiskPopulation(formal_rows([.1] * 100 + [.2] * 20 + [.3] * 90,
                                          [False] * 100 + [True] * 20 + [False] * 90), 1, 0)
    pop.weights[:] = 1
    pop.weights_float[:] = 1
    result, search = study.direction_search(pop, decision.NEG, np.asarray([0., .1, .2, .3, 1.]))
    assert [x[:2] for x in result] == [(.1, 100), (.3, 210), (1., 210)]
    assert search["breakpoints"] == 5
    neg = [(.15, 10, .05000000000000001), (.2, 10, .04), (.1, 10, .05)]
    pos = [(.7, 10, .03), (.8, 10, .03)]
    assert study.pair_points(2, neg, pos) == (decision.RiskPoint(2, .2, .8), 6)
    assert study.pair_points(2, [(.3, 10, .01)], [(.6, 10, .01)]) == (None, 0)
    assert study.pair_points(1, [(.8, 10, .01)], [(.6, 10, .01)]) == (None, 0)
    assert study.pair_points(1, [], pos) == (decision.RiskPoint(1, None, .8, neg_enabled=False), 0)
    assert study.pair_points(1, neg, []) == (None, 0)


def test_T07_scope_and_artifact_physical_isolation(tmp_path, monkeypatch):
    held_rows = formal_rows([.1], [False], fold=lambda _: 4)
    wire_rows = json.loads(json.dumps(formal_rows([.1], [False])))
    assert study.RiskPopulation(wire_rows, 1, 0).population == {"games": 1, "pres": 1, "rows": 1}
    with pytest.raises(ValueError, match="折"):
        study.RiskPopulation(held_rows, 1, 0)
    with pytest.raises(ValueError, match="Fold 0"):
        study.select_point(study.RiskPopulation(held_rows, 1, 1))
    root = tmp_path / decision.SELECTION_TYPE
    choice = selection_fixture(root)
    diag = tmp_path / decision.DIAGNOSTIC_TYPE
    result = publish_artifact(diag, manifest_fields={
        "artifact_type": decision.DIAGNOSTIC_TYPE, "schema_version": decision.DIAGNOSTIC_TYPE,
        "artifact_identity": diag.name, "selection_manifest_digest": choice.manifest_digest,
    }, files={"diagnostic.json": b"{}"})
    mixed_path = tmp_path / "mixed"
    mixed = selection_fixture(mixed_path, extra_files={"diagnostic.json": b"{}"})
    failed_path = tmp_path / "failed"
    failed = selection_fixture(failed_path, status="FAILED")
    opened = []
    read = matrix_planner.read_artifact_file

    def track(artifact, name):
        opened.append(name)
        return read(artifact, name)

    monkeypatch.setattr(matrix_planner, "read_artifact_file", track)
    lineage = dict(e1_digest="e1", teammate_digest="mate", capsule_digest="capsule")
    matrix_planner.epoch35_thresholds(root, expected_digest=choice.manifest_digest, **lineage)
    with pytest.raises(ValueError):
        matrix_planner.epoch35_thresholds(diag, expected_digest=result.manifest_digest, **lineage)
    with pytest.raises(ValueError):
        matrix_planner.epoch35_thresholds(mixed_path, expected_digest=mixed.manifest_digest, **lineage)
    assert opened == ["selection.json"]
    with pytest.raises(ValueError, match="Fold 4"):
        study.frozen_selection(failed_path, failed.manifest_digest)
