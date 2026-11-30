"""在冻结 E1 上细分双狼报告，评价队友概率和固定 E2 认知区域。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import analyze_observer_dtrs_report_state_risk as risk
from scripts import analyze_observer_dtrs_team_event as development
from scripts import fit_observer_dtrs_report_state as e1
from werewolf.artifact_io import (
    canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, read_artifact_file,
    sha256_bytes,
)
from werewolf.observer_dtrs import report_state_decision as decision, report_state_probability as probability
from werewolf.observer_dtrs.report_state_probability import split_teammate_probability as four_probabilities
from werewolf.observer_dtrs.context import ObserverContext
from werewolf.observer_dtrs.labels import label_from_observation
from werewolf.tom.protocol import BOOTSTRAP_VERSION, bootstrap_indices


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = e1.frozen.DATA / "dtrs/report-state-teammate"
ARTIFACT_TYPE = "observer_dtrs_report_state_teammate"
CONSTANT, CONTEXT, TOM = "constant", "context_only", "tom_conditioned"
COLUMNS = {CONSTANT: (), CONTEXT: (7, 8, 9), TOM: tuple(range(10))}
METHODS = tuple(COLUMNS)
CONSERVATIVE = "conservative_interval"
STATE_NAMES = ("E00", "E01", "E10", "E11")
EVENTS = ("self", "teammate", "team")
BASE_FIELDS = ("q0", "q1", "q2", "ps", "pT")
REGIONS = decision.REGIONS
NEG, BND, POS = REGIONS
BUDGET = Fraction("0.10")
THRESHOLDS = decision.Thresholds.shared(0.15199915094681235, 0.760076622826904)
LOG_LOSS_FLOOR = 1e-12


@dataclass(frozen=True, slots=True)
class Sample:
    context: ObserverContext
    attempt_id: str
    features: tuple[float, ...]
    report_status: str
    successful_empty: bool
    state4: int | None

    @property
    def game_id(self):
        return self.context.game_id

    @property
    def sample_id(self):
        return self.game_id, self.context.boundary_id, self.context.observer_id

    @property
    def state(self):
        """折回冻结 E1 的三态，供既有联结与人口核对使用。"""
        return None if self.state4 is None else min(self.state4, 2)


def pre_samples(pre, wolves, reports, q_record, *, attempt_id):
    matrix = development.bind_q(pre, q_record)
    links = {link.observer_id: link.observation_id for link in pre.belief_observation_links}
    for ctx, features in probability.pre_features(pre, wolves, matrix):
        report_id = links[ctx.observer_id]
        observation = reports.get(report_id)
        state, empty = None, False
        try:
            label = label_from_observation(ctx, observation)
        except (TypeError, ValueError):
            status = "invalid_or_misbound"
        else:
            status = label.observation_status
            if observation is not None and (label.attempt_id, label.observation_id) != (attempt_id, report_id):
                status = "invalid_or_misbound"
            elif label.label_observed:
                raw = label.raw_suspicion_support
                empty = not raw
                ys = ctx.acting_wolf in raw
                ym = any(seat != ctx.acting_wolf and seat in raw for seat in ctx.alive_wolf_ids)
                # 单狼仅用 00、10 编码自身事件，队友事件不适用。
                state = 2 * int(ys) + int(ym)
        yield Sample(ctx, attempt_id, features, status, empty, state)


def four_state_support(rows, *, single=False):
    counts = Counter(row.state4 for row in rows)
    states = {0: "S0", 2: "S1"} if single else dict(enumerate(STATE_NAMES))
    valid = [row for row in rows if row.state4 is not None]
    conditioned = [] if single else [row for row in valid if row.state4 >= 2]
    return {
        "games": len({row.game_id for row in rows}),
        "pres": len({row.sample_id[:2] for row in rows}),
        "records": len(rows), "successful_records": len(valid), "unobserved_records": counts[None],
        "successful_empty": sum(row.successful_empty for row in rows),
        "report_statuses": dict(Counter(row.report_status for row in rows)),
        "states": {name: {"records": counts[state],
                          "games": len({row.game_id for row in rows if row.state4 == state})}
                   for state, name in states.items()},
        "conditional_population": None if single else {
            "records": len(conditioned), "games": len({row.game_id for row in conditioned}),
            "E10": counts[2], "E11": counts[3],
        },
    }


@dataclass(frozen=True)
class ConditionalData:
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    game_count: int


def conditional_data(rows):
    valid = [row for row in rows if row.context.wolf_count == 2 and row.state4 is not None]
    selected = np.asarray([row.state4 >= 2 for row in valid], dtype=bool)
    if not selected.any():
        raise ValueError("双狼训练或选择人口中没有 E10/E11")
    weights = e1.frozen.game_weights(valid)[selected]
    return ConditionalData(np.asarray([row.features for row in valid])[selected],
                           np.asarray([row.state4 == 3 for row in valid], dtype=int)[selected],
                           weights, len({row.game_id for row in valid}))


def fit_condition(method, data, regularization=None):
    weights = data.weights / data.weights.sum()
    columns = COLUMNS[method]
    params = {"features": [probability.FEATURES[i] for i in columns], "lambda": regularization}
    if method == CONSTANT:
        return {**params, "rate": float(weights[data.labels == 1].sum())}
    return {**params, **e1.fit_head(data.features[:, columns], data.labels, weights, regularization)}


def predict_r(method, params, features):
    """条件头只接收与 E1 同序的合法特征，不接收报告标签。"""
    if method == CONSTANT:
        return np.full(len(features), params["rate"])
    return probability.binary_head_probability(features[:, COLUMNS[method]], params)


def log_loss(true_probability):
    return -np.log(np.maximum(true_probability, LOG_LOSS_FLOOR))


def select_regularization(partitions, folds):
    """内层只用条件头评分，避免内层 E1 折外值间接使用外层留出折。"""
    totals = {(method, value): np.zeros(2) for method in (CONTEXT, TOM) for value in e1.LAMBDA_GRID}
    mass = 0.0
    for held in folds:
        train = conditional_data([row for fold in folds if fold != held for row in partitions[fold]])
        valid = conditional_data(partitions[held])
        weights = valid.weights * valid.game_count
        mass += weights.sum()
        for (method, value), scores in totals.items():
            params = fit_condition(method, train, value)
            r = predict_r(method, params, valid.features)
            losses = [(r - valid.labels) ** 2, log_loss(np.where(valid.labels, r, 1 - r))]
            scores += np.asarray(losses) @ weights
    return {
        "selection_folds": folds,
        "scores": {method: {str(value): dict(zip(("r_brier", "r_log_loss"), totals[method, value] / mass, strict=True))
                            for value in e1.LAMBDA_GRID} for method in (CONTEXT, TOM)},
        "best_lambda": {method: min(e1.LAMBDA_GRID, key=lambda value: (*totals[method, value], -value))
                        for method in (CONTEXT, TOM)},
    }


def fit_all(partitions, folds):
    selection = select_regularization(partitions, folds)
    data = conditional_data([row for fold in folds for row in partitions[fold]])
    return ({method: fit_condition(method, data, selection["best_lambda"].get(method)) for method in METHODS}, selection)


def regions(ps, pm, pT, thresholds):
    def classify(p):
        return np.where(p <= thresholds.beta_s, NEG, np.where(p >= thresholds.alpha_s, POS, BND))

    return np.column_stack((classify(ps), classify(pm), classify(pT)))


def interval_regions(base, thresholds):
    _, lower, _, ps, upper = base.T
    result = regions(ps, lower, upper, thresholds)
    result[:, 1] = np.where(upper <= thresholds.beta_s, NEG, np.where(lower >= thresholds.alpha_s, POS, BND))
    return result


def event_hits(state4):
    return state4 >= 2, state4 % 2 == 1, state4 != 0


def risk_report(pop, state4, labels, *, thresholds=THRESHOLDS):
    events, unmet, unsupported = {}, [], []
    for event, values, hits in zip(EVENTS, labels.T, event_hits(state4), strict=True):
        cells = {region: pop.support(values == region) for region in REGIONS}
        events[event] = {
            "coverage": development._ratio(sum(cells[d]["weight_units"] for d in (NEG, POS)), pop.total_units),
            "bnd_fraction": cells[BND]["game_equal_mass"], "regions": cells,
        }
        for direction in (NEG, POS):
            cell = cells[direction]
            errors = pop.support((values == direction) & (hits == (direction == NEG)))
            mass, error_mass = cell["weight_units"], errors["weight_units"]
            met = development._risk_met(mass, error_mass, BUDGET) if mass else None
            cell.update(risk=development._ratio(error_mass, mass), error_support=errors, empirical_budget_met=met)
            if met is None:
                unsupported.append(f"{event}/{direction}")
            elif not met:
                unmet.append(f"{event}/{direction}")
    ranked = np.where(labels == POS, 2, np.where(labels == BND, 1, 0))
    violations = (ranked[:, :2] > ranked[:, 2:]).any(axis=1)
    union_violations = ((thresholds.alpha_s > 2 * thresholds.beta_s)
                        & (labels[:, :2] == NEG).all(axis=1) & (labels[:, 2] == POS))
    return {"events": events, "all_six_budgets_met": not (unmet or unsupported),
            "over_budget": unmet, "no_support": unsupported, "consistent": not bool((violations | union_violations).any()),
            "order_violations": pop.support(violations),
            "both_negative_team_positive_violations": pop.support(union_violations),
            "joint_regions": dict(Counter("/".join(row) for row in labels))}


def matrix_report(rows, labels, reference):
    """按 PRE 去重观察者集合，分开计量席位集合与预测方向。"""
    by_pre = defaultdict(list)
    for i, row in enumerate(rows):
        by_pre[row.sample_id[:2]].append(i)
    positions = [(axis, region) for axis in range(len(EVENTS)) for region in REGIONS]
    names = [f"{EVENTS[axis]}/{region}" for axis, region in positions]
    counts = {name: Counter() for name in names}
    pairs = defaultdict(Counter)
    activation, base_activation, new_sets = Counter(), Counter(), Counter()
    duplicate_pres, overlapping_pres = 0, 0
    for indices in by_pre.values():
        cells = {}
        for name, (axis, region) in zip(names, positions, strict=True):
            members = {rows[i].context.observer_id for i in indices if labels[i, axis] == region}
            if members:
                cells[name] = members
                counts[name].update(nonempty_pres=1, observer_records=len(members))
        base = {frozenset(members) for name, members in cells.items() if not name.startswith("teammate/")}
        unique = {frozenset(members) for members in cells.values()}
        activation[len(cells)] += 1
        base_activation[sum(not name.startswith("teammate/") for name in cells)] += 1
        new_sets[len(unique - base)] += 1
        duplicate_pres += len(unique) < len(cells)
        any_overlap = False
        for a, b in combinations(cells, 2):
            x, y = cells[a], cells[b]
            intersection = len(x & y)
            pairs[a, b].update(coactive_pres=1, equal_sets=int(x == y), overlapping_pres=int(intersection > 0),
                               intersection_observers=intersection, union_observers=len(x | y))
            any_overlap |= bool(intersection)
        overlapping_pres += any_overlap

    extensions = {}
    for direction in (NEG, POS):
        mask = (reference[:, 1] == BND) & (labels[:, 1] == direction)
        selected = [rows[i] for i in np.flatnonzero(mask)]
        extensions[direction] = {"records": len(selected), "pres": len({row.sample_id[:2] for row in selected}),
                                 "games": len({row.game_id for row in selected})}
    contradicted = (reference[:, 1] != BND) & (reference[:, 1] != labels[:, 1])
    pair_fields = ("coactive_pres", "equal_sets", "overlapping_pres", "intersection_observers", "union_observers")
    return {
        "pres": len(by_pre), "observer_records": len(rows),
        "positions": {name: {"nonempty_pres": counts[name]["nonempty_pres"],
                             "nonempty_frequency": development._ratio(counts[name]["nonempty_pres"], len(by_pre)),
                             "observer_records": counts[name]["observer_records"]} for name in names},
        "active_positions": {str(n): activation[n] for n in range(10)},
        "self_team_active_positions": {str(n): base_activation[n] for n in range(7)},
        "distinct_teammate_sets_not_in_self_team": {str(n): new_sets[n] for n in range(4)},
        "duplicate_set_pres": duplicate_pres, "overlapping_set_pres": overlapping_pres,
        "position_pairs": {f"{a}|{b}": {field: pairs[a, b][field] for field in pair_fields}
                           for a, b in combinations(names, 2)},
        "teammate_determinate_beyond_interval": extensions,
        "forced_interval_direction_violations": int(contradicted.sum()),
    }


def score_report(rows, weights, state4, r, pm, joint):
    """子组沿用双狼基础权重，在各指标分母内统一归一。"""
    def binary(mask, estimate, truth):
        group = [SimpleNamespace(sample_id=rows[i].sample_id, game_id=rows[i].game_id, y=int(truth[i]))
                 for i in np.flatnonzero(mask)]
        if not group:
            return {"records": 0, "games": 0, "positives": 0, "brier": None, "log_loss": None, "ece": None}
        score_weights = weights[mask] / weights[mask].sum()
        p, y = estimate[mask], truth[mask]
        calibration = e1.frozen.reliability(group, e1.frozen.probability_map(group, p),
                                             e1.frozen.probability_map(group, score_weights))
        return {"records": len(group), "games": len({row.game_id for row in group}), "positives": int(y.sum()),
                "brier": float(score_weights @ ((p - y) ** 2)),
                "log_loss": float(score_weights @ log_loss(np.where(y, p, 1 - p))), **calibration}

    r_target, pm_target = state4 == 3, state4 % 2 == 1
    joint_brier = 0.5 * ((joint - np.eye(4)[state4]) ** 2).sum(axis=1)
    joint_log_loss = log_loss(joint[np.arange(len(rows)), state4])

    def scores(mask):
        normalized = weights[mask] / weights[mask].sum()
        return {"r": binary(mask & (state4 >= 2), r, r_target),
                "pm": binary(mask, pm, pm_target),
                "joint": {"brier": float(normalized @ joint_brier[mask]),
                          "log_loss": float(normalized @ joint_log_loss[mask])}}

    days = np.asarray([row.context.day for row in rows])
    phases = np.asarray([row.context.phase for row in rows])
    return {"overall": scores(np.ones(len(rows), dtype=bool)),
            "by_day": {str(day): scores(days == day) for day in sorted(set(days))},
            "by_phase": {phase: scores(phases == phase) for phase in sorted(set(phases))}}


def paired_bootstrap(pop, losses, replicates):
    """同一批游戏抽样索引用于所有队友边际 Brier 配对。"""
    draws = bootstrap_indices(pop.games, replicates, e1.frozen.BOOTSTRAP_SEED)
    per_game = {method: np.bincount(pop.row_games, weights=values, minlength=len(pop.games)) * pop.game_weights
                for method, values in losses.items()}
    samples = np.array_split(draws, 32)
    result = {}
    for first, second in combinations(METHODS, 2):
        delta = per_game[second] - per_game[first]
        boot = np.concatenate([delta[part].mean(axis=1) for part in samples if len(part)])
        result[f"{second}_minus_{first}"] = {"pm_brier_difference": float(delta.mean()),
                                             **risk.report_event.interval(boot)}
    return result


@dataclass(frozen=True)
class FoldForecast:
    fold: int
    rows: tuple[Sample, ...]
    base: np.ndarray
    r: dict[str, np.ndarray]


def forecast_fold(fold, joined, models):
    """为全部合法双狼观察者预测 r，含 Ys=0 与无可用监督者。"""
    rows, base = zip(*[(row, tuple(prediction[key] for key in BASE_FIELDS))
                       for row, prediction in joined if row.context.wolf_count == 2], strict=True)
    x = np.asarray([row.features for row in rows])
    return FoldForecast(fold, rows, np.asarray(base), {method: predict_r(method, models[method], x) for method in METHODS})


def evaluate_scope(forecasts, thresholds, replicates):
    rows = [row for f in forecasts for row in f.rows]
    base = np.concatenate([f.base for f in forecasts])
    fold_ids = [f.fold for f in forecasts for _ in f.rows]
    valid = np.asarray([row.state4 is not None for row in rows], dtype=bool)
    supervised = [row for row, keep in zip(rows, valid, strict=True) if keep]
    state4 = np.asarray([row.state4 for row in supervised], dtype=int)
    population_predictions = [risk.Prediction(row, ps, pT)
                              for row, (_, _, _, ps, pT) in zip(supervised, base[valid], strict=True)]
    pop = risk.Population(population_predictions)
    weights = pop.game_weights[pop.row_games] / len(pop.games)
    report = {"population": four_state_support(rows), "methods": {}, "preserves_frozen_e1_ps_pt": True}
    if thresholds is not None:
        reference = interval_regions(base, thresholds)
        report["conservative_interval"] = {"risk": risk_report(pop, state4, reference[valid], thresholds=thresholds),
                                           "matrix": matrix_report(rows, reference, reference)}
    pm_losses, extended = {}, {}
    for method in METHODS:
        r = np.concatenate([f.r[method] for f in forecasts])
        joint, pm = four_probabilities(base, r)
        report["methods"][method] = {
            "probability": score_report(supervised, weights, state4, r[valid], pm[valid], joint[valid]),
            "four_state_probability_checks": "passed",
        }
        if thresholds is not None:
            labels = regions(base[:, 3], pm, base[:, 4], thresholds)
            report["methods"][method].update(risk=risk_report(pop, state4, labels[valid], thresholds=thresholds),
                                             matrix=matrix_report(rows, labels, reference))
        pm_losses[method] = (pm[valid] - (state4 % 2 == 1)) ** 2
        extended[method] = r, pm, joint
    report["paired_bootstrap"] = paired_bootstrap(pop, pm_losses, replicates)

    records = []
    for i, (row, fold) in enumerate(zip(rows, fold_ids, strict=True)):
        ctx = row.context
        records.append({
            "fold": fold, "game_id": ctx.game_id, "attempt_id": row.attempt_id, "boundary_id": ctx.boundary_id,
            "prefix_digest": ctx.prefix_digest, "step_index": ctx.step_index, "acting_wolf": ctx.acting_wolf,
            "alive_wolf_ids": ctx.alive_wolf_ids, "observer_id": ctx.observer_id,
            "e1": dict(zip(BASE_FIELDS, base[i].tolist(), strict=True)),
            "methods": {method: {"r": float(r[i]), "pm": float(pm[i]),
                                 **dict(zip(STATE_NAMES, joint[i].tolist(), strict=True))}
                        for method, (r, pm, joint) in extended.items()},
        })
    return report, records


def run_study(partitions, e1_oof, e1_outer_selection, e1_model, thresholds, *,
              replicates=e1.BOOTSTRAP_REPLICATES):
    """直接联结 E1 封存折外结果，条件头独立做分组嵌套选择。"""
    matches, e1_selections = risk.match_oof(partitions, e1_oof, e1_outer_selection)
    oof_by_fold = defaultdict(list)
    for match, baseline in zip(matches, e1_oof, strict=True):
        oof_by_fold[baseline["fold"]].append((match.sample, baseline))
    folds = development.SELECTION_FOLDS
    outer_selections, forecasts = {}, []
    for held in folds:
        models, selection = fit_all(partitions, tuple(fold for fold in folds if fold != held))
        outer_selections[str(held)] = selection
        forecasts.append(forecast_fold(held, oof_by_fold[held], models))
        print(f"完成队友条件头外层 Fold {held}：{len(forecasts[-1].rows)} 条双狼预测", flush=True)
    oof_report, oof_records = evaluate_scope(forecasts, thresholds, replicates)

    models, selection = fit_all(partitions, folds)
    held = development.EVALUATION_FOLD
    rows = partitions[held]
    x = np.asarray([row.features for row in rows])
    joint = probability.probabilities(probability.log_probabilities(e1_model, x), x)
    baseline = [probability.probability_record(p) for p in joint]
    for row, record in zip(rows, baseline, strict=True):
        decision.event_probabilities(record, row.context.wolf_count)
    summary, fold4_records = evaluate_scope([forecast_fold(held, zip(rows, baseline, strict=True), models)],
                                            thresholds, replicates)
    return models, {"outer_selection": outer_selections, "selection": selection,
                    "e1_oof_selections": {str(fold): selection for fold, selection in e1_selections.items()},
                    "oof": oof_report, "fold4": summary}, oof_records, fold4_records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch35-q", type=Path)
    parser.add_argument("--q-digest")
    parser.add_argument("--e1", type=Path)
    parser.add_argument("--e1-digest")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    explicit = (args.epoch35_q, args.q_digest, args.e1, args.e1_digest, args.output)
    if any(explicit) and not all(explicit):
        parser.error("Epoch 35 requires --epoch35-q --q-digest --e1 --e1-digest --output")
    destination = args.output or DESTINATION
    e1_path, e1_digest = (args.e1, args.e1_digest) if args.epoch35_q else (e1.DESTINATION, e1.E1_MANIFEST_DIGEST)
    if os.path.lexists(destination):
        raise FileExistsError(f"已有队友报告状态 Artifact：{destination}")
    archive = open_artifact_envelope(e1_path, expected_artifact_type=probability.ARTIFACT_TYPE,
                                     expected_schema_version=probability.ARTIFACT_TYPE)
    if archive.manifest_digest != e1_digest:
        raise ValueError("需要已封存的 E1 正式产物")
    e1_results = json.loads(read_artifact_file(archive, "results.json"))
    e1_model = probability.load_development_model(e1_path)
    rule, input_options = None, {}
    if args.epoch35_q:
        input_options["epoch35_q"] = (args.epoch35_q, args.q_digest)
    else:
        rule = decision.load_shared_rule(risk.DESTINATION, probability_manifest_digest=archive.manifest_digest)
        if rule.thresholds != THRESHOLDS:
            raise ValueError("研究只使用已指定的冻结 E2 共享阈值")
    partitions, lineage = development.load_development(development.DEVELOPMENT_FOLDS, build_samples=pre_samples,
                                                        **input_options)
    if any(archive.manifest.get(key) != value for key, value in lineage.items()):
        raise ValueError("E1 与固定 Development、Fold 或 Q 来源不符")
    if {str(fold): e1.population(rows) for fold, rows in partitions.items()} != e1_results["fold_populations"]:
        raise ValueError("四态标签折回三态后与封存 E1 的分折人口不符")
    e1_oof = [json.loads(line) for line in read_artifact_file(archive, "oof_predictions.jsonl").splitlines()]
    population = {}
    for name, rows in [*partitions.items(), ("all", [row for rows in partitions.values() for row in rows])]:
        population[str(name)] = {
            "double": four_state_support([row for row in rows if row.context.wolf_count == 2]),
            "single": four_state_support([row for row in rows if row.context.wolf_count == 1], single=True),
        }
    with threadpool_limits(limits=1, user_api="blas"):
        models, results, oof, fold4 = run_study(
            partitions, e1_oof, e1_results["outer_selection"], e1_model, rule.thresholds if rule else None)

    files = (Path(__file__), Path(e1.__file__), Path(risk.__file__), Path(probability.__file__))
    source = {"git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "file_sha256": {str(path.resolve().relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in files}}
    identity = {**lineage, "e1_manifest_digest": archive.manifest_digest,
                "e2_manifest_digest": rule.rule_manifest_digest if rule else None,
                "source": source}
    results.update({
        **identity, "scope": "development_internal_teammate_diagnostic", "population_by_fold": population,
        "protocol": {"primary_metric": "pm_brier", "selection": "inner_r_brier_then_r_log_loss_then_larger_lambda",
                     "lambda_grid": e1.LAMBDA_GRID, "thresholds": rule.thresholds.to_record() if rule else None,
                     "risk_budget": float(BUDGET),
                     "weights": "equal_game_then_equal_successful_dual_observer_record",
                     "conditional_weighting": "restrict_base_weights_to_E10_E11_then_renormalize",
                     "brier": {"binary": "weighted_mean_squared_error",
                               "joint": "half_weighted_mean_sum_squared_error"},
                     "log_loss_true_probability_floor": LOG_LOSS_FLOOR, "bins": e1.frozen.BIN_EDGES,
                     "bootstrap": {"version": BOOTSTRAP_VERSION, "unit": "game", "scope": "fixed_predictions",
                                   "replicates": e1.BOOTSTRAP_REPLICATES, "seed": e1.frozen.BOOTSTRAP_SEED},
                     "matrix_population": "all_eligible_dual_observers"},
    })
    published = publish_artifact(destination, manifest_fields={
        "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": destination.name, **identity,
    }, files={"models.json": canonical_json_bytes(models), "results.json": canonical_json_bytes(results),
              "oof_predictions.jsonl": canonical_jsonl_bytes(oof), "fold4_predictions.jsonl": canonical_jsonl_bytes(fold4)})
    print(json.dumps({"path": str(destination), "manifest_digest": published.manifest_digest,
                      "oof_records": len(oof), "fold4_records": len(fold4)}), flush=True)


if __name__ == "__main__":
    main()
