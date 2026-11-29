"""六向共享切点的独立穷举、封存联结与区域迁移回归。"""

import json
from itertools import product
import random

import numpy as np
import pytest

from scripts import analyze_observer_dtrs_six_risk as study
from tests.observer_dtrs.test_teammate_report_state import make_rows
from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, publish_artifact
from werewolf.observer_dtrs.report_state_probability import probability_record


def exhaustive(probabilities, states, weights):
    """直接枚举每个 beta/alpha 对并逐行重算六项条件风险。"""
    grid = {0., 1., *probabilities.flatten()}
    candidates = []
    for beta, alpha in product(grid, repeat=2):
        if beta >= alpha:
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
    ((.6, .6, .7), (.91, .91, .96), (.7, .91)),
    ((.1, .05, .15), (.35, .3, .45), (.15, .3)),
    ((0., 0., 0.), (1., 1., 1.), (0., 1.)),
))
def test_domain_includes_both_sides_of_half_and_endpoints(miss, hit, expected):
    rule, result, cuts = study.select_shared(np.asarray([miss, hit]), np.asarray([0, 3]), [1, 1])
    assert (rule.beta_s, rule.alpha_s) == expected
    assert result["optimized_mean_coverage"] == 1 and result["compatible_pairs"] >= 1
    assert rule.beta_s in cuts["NEG"] and rule.alpha_s in cuts["POS"]


def test_tied_probability_block_and_exact_budget_tie():
    probabilities = np.asarray([[.25] * 3, [.5] * 3, [.75] * 3])
    rule, result, _ = study.select_shared(probabilities, np.asarray([0, 0, 3]), [9, 1, 9])
    assert (rule.beta_s, rule.alpha_s) == (.25, .5)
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


def test_archive_binding_and_legal_both_negative_team_positive():
    rows = make_rows("game")
    archive = list(forecast_records(rows, 0, held=True))
    scope = study.match_predictions({0: rows}, (0,), archive)
    report = study.evaluate_scope(*scope, study.SharedThresholds(.4, .8))
    assert report["shared_six_risk"]["risk"]["joint_regions"] == {"NEG/NEG/POS": 5}
    assert report["shared_six_risk"]["risk"]["consistent"]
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
