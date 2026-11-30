"""在封存四态预测上选择三对象共享阈值并诊断 Development 风险。"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from scripts import analyze_observer_dtrs_report_state_risk as e2
from scripts import fit_observer_dtrs_teammate as teammate
from werewolf.artifact_io import canonical_json_bytes, open_artifact_envelope, publish_artifact, read_artifact_file, sha256_bytes


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = e2.development.frozen.DATA / "dtrs/report-state-six-risk"
ARTIFACT_TYPE = "observer_dtrs_report_state_six_risk"
TEAMMATE_DIGEST = "bcd28a0c94009dc61fc87b5f44cb2638d1ddc47cfb8d849e8122728d50dfbd09"
EXPECTED = {
    "oof": {"games": 3726, "pres": 11405, "records": 47647},
    "fold4": {"games": 941, "pres": 2904, "records": 12082},
}
NEG, _, POS = teammate.REGIONS


@dataclass(frozen=True)
class SharedThresholds:
    """双狼离线研究允许阈值对位于 0.5 的同一侧。"""
    beta_s: float
    alpha_s: float

    def __post_init__(self):
        if not 0 <= self.beta_s < self.alpha_s <= 1:
            raise ValueError("要求 0 ≤ beta < alpha ≤ 1")

    def to_record(self):
        return {"beta": self.beta_s, "alpha": self.alpha_s}


FROZEN = SharedThresholds(teammate.THRESHOLDS.beta_s, teammate.THRESHOLDS.alpha_s)


def shared_cuts(probabilities, states, weights):
    """在同分块并集上分别扩张 NEG、POS，含各自的边界切点。"""
    count = len(teammate.EVENTS)
    columns = tuple(zip(probabilities.T.tolist(), teammate.event_hits(states), strict=True))
    for direction, endpoint in ((NEG, 0.), (POS, 1.)):
        blocks = {endpoint: [0] * (2 * count)}
        for event, (scores, truth) in enumerate(columns):
            for score, hit, weight in zip(scores, truth, weights, strict=True):
                block = blocks.setdefault(score, [0] * (2 * count))
                block[event] += weight
                if hit == (direction == NEG):
                    block[count + event] += weight
        yield direction, e2.cumulative_cuts(blocks, direction, count)


def feasible_cuts(cuts):
    event_stats = {event: {"supported": 0, "feasible": 0, "min_feasible": None, "max_feasible": None}
                   for event in teammate.EVENTS}
    tested, feasible = 0, []
    for cut in cuts:
        tested += 1
        accepted = []
        for event, mass, errors in zip(teammate.EVENTS, cut.mass, cut.errors, strict=True):
            stats = event_stats[event]
            stats["supported"] += mass > 0
            ok = e2.development._risk_met(mass, errors, teammate.BUDGET)
            accepted.append(ok)
            if ok:
                stats["feasible"] += 1
                if stats["min_feasible"] is None:
                    stats["min_feasible"] = stats["max_feasible"] = cut.threshold
                else:
                    stats["min_feasible"] = min(stats["min_feasible"], cut.threshold)
                    stats["max_feasible"] = max(stats["max_feasible"], cut.threshold)
        if all(accepted):
            feasible.append(cut)
    failures = {event: "no_support" if not stats["supported"] else "risk_budget_unmet"
                for event, stats in event_stats.items() if not stats["feasible"]}
    reason = None if feasible else "event_infeasible" if failures else "no_common_feasible_cut"
    return feasible, {"tested": tested, "common_feasible": len(feasible), "events": event_stats,
                      "event_failures": failures, "reason": reason}


def select_shared(probabilities, states, weights):
    feasible, diagnostics = {}, {}
    for direction, cuts in shared_cuts(probabilities, states, weights):
        feasible[direction], diagnostics[direction] = feasible_cuts(cuts)

    neg_cuts, pos_cuts = feasible[NEG], feasible[POS]
    i = pair_count = 0
    best_neg = best = best_key = None
    # NEG 可行切点升序，POS 从最小 alpha 开始扫描。每步保留相容的最优 NEG。
    for pos in reversed(pos_cuts):
        while i < len(neg_cuts) and neg_cuts[i].threshold < pos.threshold:
            candidate = neg_cuts[i]
            if best_neg is None or (-sum(candidate.mass), candidate.threshold) < (
                    -sum(best_neg.mass), best_neg.threshold):
                best_neg = candidate
            i += 1
        pair_count += i
        if best_neg is not None:
            key = (-sum(best_neg.mass) - sum(pos.mass), best_neg.threshold, -pos.threshold)
            if best_key is None or key < best_key:
                best, best_key = (best_neg, pos), key

    reason = None
    if best is None:
        reason = "direction_infeasible" if not neg_cuts or not pos_cuts else "no_ordered_pair"
    thresholds = SharedThresholds(best[0].threshold, best[1].threshold) if best else None
    result = {
        "feasible": best is not None, "reason": reason, "compatible_pairs": pair_count,
        "thresholds": thresholds.to_record() if thresholds else None,
        "directions": diagnostics,
        "selected": {direction: {"threshold": cut.threshold, "mass": dict(zip(teammate.EVENTS, cut.mass, strict=True)),
                                 "errors": dict(zip(teammate.EVENTS, cut.errors, strict=True))}
                     for direction, cut in zip((NEG, POS), best, strict=True)} if best else None,
        "optimized_mean_coverage": (-best_key[0] / (len(teammate.EVENTS) * sum(weights))) if best else None,
    }
    if reason == "no_ordered_pair":
        result["order_conflict"] = {"min_feasible_beta": neg_cuts[0].threshold,
                                    "max_feasible_alpha": pos_cuts[0].threshold}
    cut_lists = {direction: [cut.threshold for cut in cuts] for direction, cuts in feasible.items()}
    return thresholds, result, cut_lists


def match_predictions(partitions, folds, records):
    """原始四态标签按验收过的 PRE、游戏尝试及观察者身份联结。"""
    expected = {row.sample_id: (fold, row) for fold in folds for row in partitions[fold]
                if row.context.wolf_count == 2}
    matched, base, probabilities = [], [], []
    for record in records:
        key = tuple(record[name] for name in ("game_id", "boundary_id", "observer_id"))
        if key not in expected:
            raise ValueError(f"四态预测重复或不属于指定双狼分折人口：{key}")
        fold, row = expected.pop(key)
        ctx = row.context
        actual = (record["fold"], record["attempt_id"], record["prefix_digest"], record["step_index"],
                  record["acting_wolf"], tuple(record["alive_wolf_ids"]))
        binding = (fold, row.attempt_id, ctx.prefix_digest, ctx.step_index, ctx.acting_wolf, ctx.alive_wolf_ids)
        if binding != actual:
            raise ValueError(f"四态预测身份不匹配：{key}")
        if row.state4 is None:
            continue
        old = record["e1"]
        ps, pT = old["ps"], old["pT"]
        pm = record["methods"][teammate.TOM]["pm"]
        matched.append(e2.Prediction(row, ps, pT))
        base.append(tuple(old[field] for field in teammate.BASE_FIELDS))
        probabilities.append((ps, pm, pT))
    if expected:
        raise ValueError(f"缺少 {len(expected)} 条双狼预测，首条为 {next(iter(expected))}")
    return e2.Population(matched), np.asarray(base), np.asarray(probabilities)


def evaluate_scope(pop, base, probabilities, thresholds):
    rows = [item.sample for item in pop.rows]
    states = np.asarray([row.state4 for row in rows], dtype=int)
    report = {"population": teammate.four_state_support(rows)}
    labels_by_rule = []
    for method, rule in (("frozen", FROZEN), ("shared_six_risk", thresholds)):
        if rule is None:
            report[method] = None
            continue
        labels = teammate.regions(*probabilities.T, rule)
        labels_by_rule.append(labels)
        risk = teammate.risk_report(pop, states, labels, thresholds=rule)
        # 阈值分区可出现 NN/P，但三项若同时作为确定前提则与并集定义冲突。
        union_conflict = (labels[:, :2] == NEG).all(axis=1) & (labels[:, 2] == POS)
        covered = sum(event["regions"][direction]["weight_units"]
                      for event in risk["events"].values() for direction in (NEG, POS))
        report[method] = {"thresholds": rule.to_record(), "risk": risk,
                          "both_negative_team_positive_commitment_conflict": pop.support(union_conflict),
                          "mean_coverage": covered / (len(teammate.EVENTS) * pop.total_units),
                          "matrix": teammate.matrix_report(rows, labels, teammate.interval_regions(base, rule))}

    report["frozen_to_shared_migration"] = None
    if thresholds is not None:
        old, new = labels_by_rule
        report["frozen_to_shared_migration"] = {
            event: {source: {target: pop.support((a == source) & (b == target)) for target in teammate.REGIONS}
                    for source in teammate.REGIONS}
            for event, a, b in zip(teammate.EVENTS, old.T, new.T, strict=True)
        }
    return report


def load_scope(archive, partitions, name, filename, folds, *, historical=True):
    records = (json.loads(line) for line in read_artifact_file(archive, filename).splitlines())
    pop, base, probabilities = match_predictions(partitions, folds, records)
    size = {"games": len(pop.games), "pres": len({row.sample.sample_id[:2] for row in pop.rows}),
            "records": len(pop.rows)}
    if historical and size != EXPECTED[name]:
        raise ValueError(f"{name} 双狼研究人口不符：{size}")
    return pop, base, probabilities


def single_wolf_study(partitions, e1_archive):
    data = json.loads(read_artifact_file(e1_archive, "results.json"))
    records = [json.loads(line) for line in read_artifact_file(e1_archive, "oof_predictions.jsonl").splitlines()]
    oof, _ = e2.match_oof(partitions, records, data["outer_selection"])
    training = [row for row in oof if row.wolf_count == 1 and row.sample.state is not None]
    model = teammate.probability.load_development_model(e1_archive.path)
    held = e2.frozen_predictions(
        [row for row in partitions[e2.development.EVALUATION_FOLD]
         if row.context.wolf_count == 1 and row.state is not None], model)
    budgets = e2.BUDGETS[e2.decision.MAIN_CONFIGURATION]
    selection = e2.select_thresholds(e2.direction_cuts(training), budgets, shared=True)
    if not selection["feasible"]:
        return {"selection": selection, "thresholds": None, "oof": None, "fold4": None}
    rule = e2.Thresholds(**selection["thresholds"])
    return {"selection": selection, "thresholds": {"beta": rule.beta_s, "alpha": rule.alpha_s},
            "oof": e2.evaluate_rule(e2.Population(training), rule, budgets, subgroups=False)["overall"],
            "fold4": e2.evaluate_rule(e2.Population(held), rule, budgets, subgroups=False)["overall"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch35-q", type=Path)
    parser.add_argument("--q-digest")
    parser.add_argument("--e1", type=Path)
    parser.add_argument("--e1-digest")
    parser.add_argument("--teammate", type=Path)
    parser.add_argument("--teammate-digest")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    explicit = (args.epoch35_q, args.q_digest, args.e1, args.e1_digest, args.teammate, args.teammate_digest, args.output)
    if any(explicit) and not all(explicit):
        parser.error("Epoch 35 requires Q, E1 and teammate paths and digests plus --output")
    destination = args.output or DESTINATION
    if os.path.lexists(destination):
        raise FileExistsError(f"已有六向 Shared-risk Artifact：{destination}")
    archive = open_artifact_envelope(args.teammate or teammate.DESTINATION, expected_artifact_type=teammate.ARTIFACT_TYPE,
                                     expected_schema_version=teammate.ARTIFACT_TYPE)
    if archive.manifest_digest != (args.teammate_digest or TEAMMATE_DIGEST):
        raise ValueError("需要研究者指定的四态概率封存")
    models = json.loads(read_artifact_file(archive, "models.json"))
    if not args.epoch35_q and models[teammate.TOM]["lambda"] != .0001:
        raise ValueError("封存 ToM-conditioned 最终正则参数不符")
    dev = e2.development
    input_options = {"epoch35_q": (args.epoch35_q, args.q_digest)} if args.epoch35_q else {}
    partitions, lineage = dev.load_development(dev.DEVELOPMENT_FOLDS, build_samples=teammate.pre_samples, **input_options)
    if any(archive.manifest.get(key) != value for key, value in lineage.items()):
        raise ValueError("四态预测与 Development、Fold 或 Q 来源不符")

    oof = load_scope(archive, partitions, "oof", "oof_predictions.jsonl", dev.SELECTION_FOLDS,
                     historical=not args.epoch35_q)
    pop, _, probabilities = oof
    states = np.asarray([row.sample.state4 for row in pop.rows], dtype=int)
    thresholds, selection, cuts = select_shared(probabilities, states, pop.units)
    oof_report = evaluate_scope(*oof, thresholds)
    held = load_scope(archive, partitions, "fold4", "fold4_predictions.jsonl", (dev.EVALUATION_FOLD,),
                      historical=not args.epoch35_q)
    held_report = evaluate_scope(*held, thresholds)

    paths = (Path(__file__), Path(e2.__file__), Path(teammate.__file__))
    source = {"git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "file_sha256": {str(path.resolve().relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in paths}}
    identity = {**lineage, "teammate_manifest_digest": archive.manifest_digest, "source": source}
    single = None
    if args.epoch35_q:
        e1 = teammate.probability
        e1_archive = open_artifact_envelope(args.e1, expected_artifact_type=e1.ARTIFACT_TYPE,
                                            expected_schema_version=e1.ARTIFACT_TYPE)
        if (e1_archive.manifest_digest != args.e1_digest
                or archive.manifest["e1_manifest_digest"] != args.e1_digest
                or any(e1_archive.manifest.get(key) != value for key, value in lineage.items())):
            raise ValueError("队友预测、E1 和冻结 Q 的来源不一致")
        identity["e1_manifest_digest"] = e1_archive.manifest_digest
        single = single_wolf_study(partitions, e1_archive)
    results = {
        **identity, "scope": "development_internal_double_wolf_six_risk", "probability_method": teammate.TOM,
        "final_lambda": models[teammate.TOM]["lambda"], "selection": selection,
        "oof": oof_report, "fold4": held_report,
        "protocol": {"selection_folds": dev.SELECTION_FOLDS, "evaluation_fold": dev.EVALUATION_FOLD,
                     "budget": float(teammate.BUDGET), "support": "nonzero_weight_per_event_and_direction",
                     "weighting": "equal_game_within_successful_double_wolf_population",
                     "threshold_domain": "0 <= beta < alpha <= 1",
                     "boundary": "p <= beta NEG; p >= alpha POS",
                     "objective": "maximize_mean_coverage", "tie_break": ["smaller_beta", "larger_alpha"],
                     "single_wolf": {"thresholds": single["thresholds"] if single else FROZEN.to_record(),
                                     "self_team_equivalent": True, "teammate_applicable": False,
                                     "evaluated_in_this_study": single is not None}},
    }
    if single is not None:
        results["single_wolf"] = single
    published = publish_artifact(destination, manifest_fields={
        "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": destination.name, **identity,
    }, files={"results.json": canonical_json_bytes(results), "feasible_cuts.json": canonical_json_bytes(cuts)})
    print(json.dumps({"path": str(destination), "manifest_digest": published.manifest_digest,
                      "feasible": selection["feasible"], "thresholds": selection["thresholds"]}), flush=True)


if __name__ == "__main__":
    main()
