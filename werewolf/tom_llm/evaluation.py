"""离线统计三种评价人口，统一使用现有概率计分。"""

from collections import Counter
import csv
from decimal import Decimal
from io import StringIO
from itertools import combinations
import math

import numpy as np

from werewolf.tom.evaluation import probability_cell, score_prediction_rows, uniform_prediction_rows
from werewolf.tom.protocol import bootstrap_indices
from werewolf.tom.scoring import game_macro_summary, paired_summary
from werewolf.artifact_io import sha256_bytes
from werewolf.tom_llm.common import digest, require
from werewolf.tom_llm.experiment import row_keys
from werewolf.tom_llm.output import EPSILON, INVALID, POSITIVE, ZERO, output_counts
from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES
from werewolf.tom_llm.task import SET_REPORT_METHODS

BOOTSTRAP = {"replicates": 10000, "confidence": .95, "seed": 1729,
             "unit": "game", "interval_method": "percentile_linear"}
TEST_METHODS = ("uniform", *SET_REPORT_METHODS, "epoch35")
TEST_EPSILONS = (EPSILON, 1e-4, 1e-3, 1e-2, 1e-1)
TEST_EVALUATION_PROTOCOL = {
    "scope": "independent_test", "prediction_protocol": SET_PROTOCOL, "methods": list(TEST_METHODS),
    "main": {"metric": "system_kl_q_parallel_p", "log": "natural", "epsilon": EPSILON},
    "secondary": ["tv", "fixed_argmax_top1_nu"],
    "additional": {"tie_aware_top1_nu": "exact_raw_nonself_maximum", "jsd_epsilon": 0.0},
    "diagnostics": {"smoothing_grid": list(TEST_EPSILONS), "jsd_check_epsilon": EPSILON,
                    "set_validity_sizes": True, "target_mass_omission": "valid_partial_sets",
                    "support_overlap": True, "timing_and_tokens": True},
    "population": {"primary": "canonical_observed_alive_nonwolf", "nu": "primary_support_lt_6",
                   "reports": ["system", "legal_only", "common_legal"]},
    "aggregation": "game_macro", "bootstrap": BOOTSTRAP,
    "paired": {"difference": "baseline_minus_epoch35", "game_tie": "exact", "interval": "pointwise_unadjusted"},
}
TEST_EVALUATION_DIGEST = digest(TEST_EVALUATION_PROTOCOL)
DISTRIBUTION_METHODS = tuple(f"distribution/{name}" for name in SET_REPORT_METHODS)
DISTRIBUTION_EVALUATION_PROTOCOL = {
    **TEST_EVALUATION_PROTOCOL,
    "prediction_protocol": DISTRIBUTION_PROTOCOL,
    "set_prediction_protocol": SET_PROTOCOL,
    "study": "post_hoc_same_test_population_output_representation_control",
    "methods": list((*TEST_METHODS, *DISTRIBUTION_METHODS)),
    "diagnostics": {**TEST_EVALUATION_PROTOCOL["diagnostics"],
                    "weight_validity_sum_zeros_entropy_top_ties": True},
    "paired": {**TEST_EVALUATION_PROTOCOL["paired"], "within_model": "distribution_minus_set"},
}
DISTRIBUTION_EVALUATION_DIGEST = digest(DISTRIBUTION_EVALUATION_PROTOCOL)
DEEPSEEK_EVALUATION_PROTOCOL = {
    **DISTRIBUTION_EVALUATION_PROTOCOL,
    "study": "deepseek_flash_responses_same_test_population",
    "methods": [*DISTRIBUTION_EVALUATION_PROTOCOL["methods"], *DEEPSEEK_RESPONSES],
}
DEEPSEEK_EVALUATION_DIGEST = digest(DEEPSEEK_EVALUATION_PROTOCOL)


def _mix(row, probability, epsilon=EPSILON):
    p = [0. if j == row["observer"] else (1 - epsilon) * x + epsilon / 6
         for j, x in enumerate(probability)]
    return {**row, "probability": p,
            "non_self_log_probability": [math.log(p[j]) for j in range(7) if j != row["observer"]]}


def _coverage(rows, protocol):
    parsed = [r["prediction"] for r in rows]
    if protocol == SET_PROTOCOL:
        return output_counts(parsed, protocol=protocol)
    if protocol == DISTRIBUTION_PROTOCOL:
        return distribution_diagnostics(rows)
    positive = [p for p in parsed if p["status"] == POSITIVE]
    zero_counts = [sum(Decimal(w).is_zero() for w in p["raw_values"]) for p in positive]
    return {**output_counts(parsed), "positive_sum_raw_zero_rows": sum(n > 0 for n in zero_counts),
            "positive_sum_raw_zero_coordinates": sum(zero_counts)}


def distribution_diagnostics(rows):
    """统计接纳的原始权重，并将概率统计限制在合法输出。"""
    predictions = [row["prediction"] for row in rows]
    valid = [p for p in predictions if p["status"] in (POSITIVE, ZERO)]
    weights = [[Decimal(w) for w in p["raw_values"]] for p in valid]
    probability = [p["probability"] for p in valid]

    def summary(values):
        return {"count": len(values), "min": min(values), "mean": math.fsum(values) / len(values),
                "p50": float(np.quantile(values, .50)), "p95": float(np.quantile(values, .95)),
                "max": max(values)} if values else {"count": 0}

    zeros = sum(w.is_zero() for vector in weights for w in vector)
    max_sizes = [p.count(max(p)) for p in probability]
    raw_sums = [float(sum(vector)) for vector in weights]
    return {
        **output_counts(predictions, protocol=DISTRIBUTION_PROTOCOL),
        "weight_sum": summary(raw_sums),
        "positive_weight_sum": summary([s for s, p in zip(raw_sums, valid, strict=True) if p["status"] == POSITIVE]),
        "zero_weight_coordinates": zeros, "valid_weight_coordinates": len(weights) * 6,
        "zero_weight_coordinate_rate": zeros / (len(weights) * 6) if weights else None,
        "entropy_nats": summary([-math.fsum(x * math.log(x) for x in p if x > 0) for p in probability]),
        "max_probability": summary([max(p) for p in probability]),
        "tied_max_rows": sum(n > 1 for n in max_sizes),
        "tied_max_rate": sum(n > 1 for n in max_sizes) / len(max_sizes) if max_sizes else None,
        "max_size_counts": {str(k): n for k, n in sorted(Counter(max_sizes).items())},
        "output_tokens": summary([r["usage"]["output_tokens"] for r in rows]),
        "elapsed_seconds": summary([r["elapsed_seconds"] for r in rows]),
    }


def compare(primary, models, games, *, epoch35=False, contrasts=None, protocol=None, method_protocols=None):
    """评估全人口、各方法合法子集和共同合法交集，按各自实际游戏簇重采样。"""
    keys = row_keys(primary)
    require(keys and len(set(keys)) == len(keys)
            and {row["game_id"] for row in primary} == set(games),
            "duplicate Primary identities or a selected game has no effective Primary rows")
    games = sorted(games)
    uniform = uniform_prediction_rows(primary)
    methods = {"uniform": [_mix(row, row["probability"]) for row in uniform]}
    if epoch35:
        methods["epoch35"] = [_mix(row, row["probability"]) for row in primary]
    diagnostics = {}
    valid_masks = {}
    positive_masks = {}
    for name, records in models.items():
        method_protocol = protocol if method_protocols is None else method_protocols[name]
        lookup = dict(zip(row_keys(records), records, strict=True))
        require(len(lookup) == len(records) and all(key in lookup for key in keys), "incomplete model row coverage")
        aligned = [lookup[key] for key in keys]
        probabilities = [row["prediction"]["probability"] for row in aligned]
        valid_masks[name] = [row["prediction"]["status"] != INVALID for row in aligned]
        if method_protocol != SET_PROTOCOL:
            positive_masks[name] = [row["prediction"]["status"] == POSITIVE for row in aligned]
        methods[name] = [_mix(row, p if p is not None else row["probability"])
                         for row, p in zip(uniform, probabilities, strict=True)]
        diagnostics[name] = {"public": _coverage(records, method_protocol), "primary": _coverage(aligned, method_protocol),
                             "nu": _coverage([r for r, q in zip(aligned, primary, strict=True)
                                              if sum(x > 0 for x in q["q"]) < 6], method_protocol)}

    draws = {}

    def indices(population):
        ids = tuple(population)
        if not ids:
            return None, None
        if ids not in draws:
            sample = bootstrap_indices(ids, BOOTSTRAP["replicates"], BOOTSTRAP["seed"])
            draws[ids] = sample, sha256_bytes(sample.tobytes())
        return draws[ids]

    def evaluate(method_rows, positions, *, paired):
        chosen = [primary[i] for i in positions]
        selected_games = sorted({row["game_id"] for row in chosen})
        nu_games = sorted({row["game_id"] for row in chosen if sum(x > 0 for x in row["q"]) < 6})
        sample, sample_digest = indices(selected_games)
        nu_sample, nu_digest = indices(nu_games)
        result = {"row_count": len(chosen), "games": selected_games, "nu_games": nu_games,
                  "bootstrap_indices_sha256": sample_digest, "nu_bootstrap_indices_sha256": nu_digest,
                  "cells": {}, "paired_left_minus_right": {}}
        if not chosen:
            return result
        for method, rows in method_rows.items():
            cell, nu_scores = probability_cell([rows[i] for i in positions], selected_games, sample,
                                                nu_games, nu_sample)
            result["cells"][method] = {**cell, "nu_game_scores": nu_scores}
        if paired:
            pairs = contrasts if contrasts is not None else combinations(result["cells"], 2)
            for left, right in pairs:
                a, b = result["cells"][left], result["cells"][right]
                metrics = {
                    "kl": {g: a["game_scores"][g]["kl"] - b["game_scores"][g]["kl"] for g in selected_games},
                    "tv": {g: a["game_scores"][g]["total_variation"] - b["game_scores"][g]["total_variation"]
                           for g in selected_games},
                    "top1_nu": {g: a["nu_game_scores"][g] - b["nu_game_scores"][g] for g in nu_games},
                }
                result["paired_left_minus_right"][f"{left} - {right}"] = {
                    metric: game_macro_summary(list(by_game.values()), nu_sample if metric == "top1_nu" else sample,
                                               BOOTSTRAP["confidence"])
                    if by_game else None for metric, by_game in metrics.items()
                } | {"by_game": metrics}
        return result

    full = list(range(len(primary)))
    legal = {name: evaluate({name: methods[name]}, [i for i in full if mask[i]], paired=False)
             for name, mask in valid_masks.items()}
    joint = [i for i in full if all(mask[i] for mask in valid_masks.values())]
    positive_only = {}
    for name, mask in positive_masks.items():
        cell = evaluate({name: methods[name]}, [i for i in full if mask[i]], paired=False)
        scores = cell["cells"].get(name, {})
        positive_only[name] = {"row_count": cell["row_count"], "game_count": len(cell["games"]),
                               "nu_row_count": scores.get("nu_row_count", 0),
                               **{m: scores[m]["point"] if scores.get(m) else None for m in ("kl", "tv", "top1_nu")}}

    return {
        "epsilon": EPSILON, "invalid_scoring_policy": "uniform_for_received_invalid_in_system_only",
        "bootstrap": BOOTSTRAP,
        "system": evaluate(methods, full, paired=True),
        "legal_only": legal, "common_legal": evaluate(methods, joint, paired=True),
        "diagnostics": diagnostics,
        **({"positive_sum_only": positive_only} if protocol != SET_PROTOCOL else {}),
        "epoch35_unmixed": (evaluate({"epoch35": primary}, full, paired=False)["cells"]["epoch35"]
                             if epoch35 else None),
    }


def _nonself(rows, vectors):
    full = np.asarray(vectors, dtype=np.float64)
    observers = np.asarray([r["observer"] for r in rows])
    require(full.shape == (len(rows), 7) and (full[np.arange(len(rows)), observers] == 0).all(),
            "invalid self coordinate")
    keep = np.arange(7) != observers[:, None]
    return full[keep].reshape(len(rows), 6)


def _normalise(probability):
    total = probability.sum(axis=1)
    require(np.isfinite(probability).all() and (probability >= 0).all()
            and (np.abs(total - 1) <= 1e-6).all(), "invalid six-seat simplex")
    return probability / total[:, None]


def tie_aware_hit(q, p):
    top = p == p.max(axis=1, keepdims=True)
    size = top.sum(axis=1)
    return ((q > 0) & top).sum(axis=1) / size, size


def jensen_shannon(q, p):
    q, p = _normalise(q), _normalise(p)
    middle = (q + p) / 2
    def relative(value):
        out = np.zeros_like(value)
        positive = value > 0
        out[positive] = value[positive] * (np.log(value[positive]) - np.log(middle[positive]))
        return out.sum(axis=1)
    values = (relative(q) + relative(p)) / 2
    require(((values >= -1e-12) & (values <= math.log(2) + 1e-12)).all(), "JSD outside its mathematical range")
    return np.clip(values, 0, math.log(2))


def _aggregate(values, groups, games):
    return {game: float(np.mean(values[groups == game])) for game in games}


def _sampling(games):
    return bootstrap_indices(games, BOOTSTRAP["replicates"], BOOTSTRAP["seed"])


def _supplement_summary(by_method, draws, *, higher=False, paired_methods=()):
    games = list(by_method["uniform"])
    require(all(list(v) == games for v in by_method.values()), "methods use different games")
    vectors = {m: np.array(list(v.values())) for m, v in by_method.items()}
    confidence = BOOTSTRAP["confidence"]
    stats = {m: game_macro_summary(v, draws, confidence) for m, v in vectors.items()}
    points = {m: cell["point"] for m, cell in stats.items()}
    ranks = {m: 1 + sum(other > points[m] if higher else other < points[m] for other in points.values())
             for m in by_method}
    paired = {}
    pairs = [(method, ref) for ref in ("uniform", "epoch35") for method in by_method if method != ref]
    for method, ref in (*pairs, *paired_methods):
        delta = vectors[method] - vectors[ref]
        wins = delta > 0 if higher else delta < 0
        ties = delta == 0
        paired.setdefault(ref, {})[method] = {
            **paired_summary(vectors[method], vectors[ref], draws, confidence),
            "wins": int(wins.sum()), "ties": int(ties.sum()),
            "losses": int(len(games) - wins.sum() - ties.sum()),
            "by_game": dict(zip(games, delta.tolist(), strict=True)),
        }
    return {"metrics": stats, "pairs": paired, "rank": ranks, "by_game": by_method}


def _diagnostic_overlap(rows, q, predictions, row_kl):
    seat_ids = np.array([[j for j in range(7) if j != r["observer"]] for r in rows])
    target = q > 0
    target_sizes = target.sum(axis=1)
    result = {}
    for method, method_rows in predictions.items():
        parts = [row["prediction"]["suspects"] for row in method_rows]
        labels = np.array(["invalid" if value is None else str(len(value)) for value in parts])
        in_set = np.asarray([[f"player{j+1}" in (value or []) for j in ids]
                             for ids, value in zip(seat_ids, parts, strict=True)])
        overlap = (target & in_set).sum(axis=1)
        omission = np.where(in_set, 0.0, q).sum(axis=1)
        eligible = np.isin(labels, list("12345"))
        missing = (target & ~in_set).any(axis=1)
        games = np.array([r["game_id"] for r in rows])
        eligible_games = sorted(set(games[eligible]))
        n = int(eligible.sum())
        result[method] = {
            "size_counts": {k: int((labels == k).sum()) for k in (*"0123456", "invalid")},
            "eligible_partial_rows": n, "eligible_games": len(eligible_games),
            "missed_rows": int((eligible & missing).sum()),
            "missed_row_rate": float(missing[eligible].mean()) if n else None,
            "mean_missing_target_mass": float(omission[eligible].mean()) if n else None,
            "game_macro_missing_target_mass": float(np.mean(list(_aggregate(
                omission[eligible], games[eligible], eligible_games).values()))) if n else None,
            "disjoint_rows": int((eligible & (overlap == 0)).sum()),
            "exact_target_set_rows": int((eligible & (target == in_set).all(axis=1)).sum()),
            "target_covered_rows": int((eligible & ~missing).sum()),
            "overlap_counts": [
                {"target_size": qn, "set_size": pn, "intersection": inter, "rows": count}
                for (qn, pn, inter), count in sorted(Counter(
                    (int(a), int(b), int(c)) for a, b, c in
                    zip(target_sizes[eligible], labels[eligible], overlap[eligible], strict=True)).items())
            ],
            "kl_by_set_size": {},
        }
        for k in (*"0123456", "invalid"):
            selected = labels == k
            included = sorted(set(games[selected]))
            result[method]["kl_by_set_size"][k] = {
                eps: {"game_macro": float(np.mean(list(_aggregate(
                    values[method][selected], games[selected], included).values()))),
                      "row_mean": float(values[method][selected].mean()), "games": len(included),
                      "rows": int(selected.sum())}
                for eps, values in row_kl.items() if included
            }
    return result


def independent_test_diagnostics(primary, models, official_system, *, paired_methods=()):
    """在主报告已核验的同一评价人口上计算冻结的 R1–R3。"""
    groups = np.asarray([r["game_id"] for r in primary])
    methods = (*TEST_METHODS, *(m for m in models if m not in SET_REPORT_METHODS))
    def summarise(scores, samples, *, higher=False):
        return _supplement_summary(scores, samples, higher=higher, paired_methods=paired_methods)

    games = official_system["games"]
    nu_games = official_system["nu_games"]
    draws, nu_draws = _sampling(games), _sampling(nu_games)
    require(sha256_bytes(draws.tobytes()) == official_system["bootstrap_indices_sha256"]
            and sha256_bytes(nu_draws.tobytes()) == official_system["nu_bootstrap_indices_sha256"],
            "diagnostic Bootstrap draws drift")
    keys = row_keys(primary)
    lookups = {m: dict(zip(row_keys(rows), rows, strict=True)) for m, rows in models.items()}
    aligned = {m: [lookup[k] for k in keys] for m, lookup in lookups.items()}
    raw = {"uniform": [r["probability"] for r in uniform_prediction_rows(primary)],
           "epoch35": [r["probability"] for r in primary]}
    for m, rows in aligned.items():
        raw[m] = [r["prediction"]["probability"] if r["prediction"]["probability"] is not None else u
                  for r, u in zip(rows, raw["uniform"], strict=True)]
    q = _nonself(primary, [r["q"] for r in primary])
    p = {m: _nonself(primary, raw[m]) for m in methods}
    nu = (q > 0).sum(axis=1) < 6
    require(nu.any() and sorted(set(groups[nu])) == nu_games, "Independent Test NU identity mismatch")

    sensitivity, row_kl = {}, {}
    for epsilon in TEST_EPSILONS:
        eps = str(epsilon)
        by_kl, by_tv, row_kl[eps] = {}, {}, {}
        for method in methods:
            scores, by_game = score_prediction_rows([_mix(row, vector, epsilon) for row, vector in zip(primary, raw[method], strict=True)], games)
            by_kl[method] = {g: by_game[g]["kl"] for g in games}
            by_tv[method] = {g: by_game[g]["total_variation"] for g in games}
            row_kl[eps][method] = np.asarray([r["kl"] for r in scores])
        sensitivity[eps] = {"kl": summarise(by_kl, draws), "tv": summarise(by_tv, draws)}
    anchor = sensitivity[str(TEST_EPSILONS[0])]
    for metric in ("kl", "tv"):
        for method in methods:
            require(abs(anchor[metric]["metrics"][method]["point"]
                        - official_system["cells"][method][metric]["point"]) <= 1e-12,
                    "R1 anchor does not match R0")

    orig_by = {m: {g: official_system["cells"][m]["nu_game_scores"][g] for g in nu_games} for m in methods}
    tie_values = {m: tie_aware_hit(q[nu], p[m][nu]) for m in methods}
    require(np.array_equal(tie_values["uniform"][0], (q[nu] > 0).sum(axis=1) / 6),
            "Uniform tie-aware reference check failed")
    tie_by = {m: _aggregate(tie_values[m][0], groups[nu], nu_games) for m in methods}
    original = summarise(orig_by, nu_draws, higher=True)
    ties = summarise(tie_by, nu_draws, higher=True)
    changes = {}
    for method in methods:
        sizes = tie_values[method][1]
        changes[method] = {
            **paired_summary(list(tie_by[method].values()), list(orig_by[method].values()),
                             nu_draws, BOOTSTRAP["confidence"]),
            "tied_rows": int((sizes > 1).sum()), "tie_rate": float((sizes > 1).mean()),
            "max_set_size_histogram": {str(k): n for k, n in sorted(Counter(map(int, sizes)).items())},
            "official_rank": original["rank"][method], "tie_aware_rank": ties["rank"][method],
        }

    jsd_by_epsilon = {}
    for epsilon in (0., TEST_EPSILONS[0]):
        row_values = {m: jensen_shannon(q, (1 - epsilon) * p[m] + epsilon / 6) for m in methods}
        by_method = {m: _aggregate(row_values[m], groups, games) for m in methods}
        jsd_by_epsilon[str(epsilon)] = {
            **summarise(by_method, draws),
            "row_bounds": {m: [float(values.min()), float(values.max())] for m, values in row_values.items()},
        }
    return {
        "r1": {"grid": list(TEST_EPSILONS), "sensitivity": sensitivity,
               "overlap": _diagnostic_overlap(primary, _normalise(q),
                                               {m: aligned[m] for m in SET_REPORT_METHODS}, row_kl)},
        "r2": {"original": original, "tie_aware": ties, "change": changes,
               "tie_rule": "exact float64 equality on the six original saved non-self probabilities"},
        "r3": {"main_epsilon": 0.0, "by_epsilon": jsd_by_epsilon,
               "normalization": "authenticated six-seat q and p normalized in float64; 0 log 0 = 0; natural logs"},
    }


def independent_test_csv(report):
    """在主 Analysis 中同时封存论文表格与逐局 CSV。"""
    supplement = report["supplement"]
    families = [
        ("R1", eps, metric, scores)
        for eps, cells in supplement["r1"]["sensitivity"].items() for metric, scores in cells.items()
    ]
    families.extend([
        ("R2", str(EPSILON), "fixed_top1_nu", supplement["r2"]["original"]),
        ("R2", "0.0", "tie_aware_top1_nu", supplement["r2"]["tie_aware"]),
        *(("R3", eps, "jsd", scores) for eps, scores in supplement["r3"]["by_epsilon"].items()),
    ])

    def encode(header, rows):
        buffer = StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    return {
        "metrics.csv": encode(
            ("phase", "epsilon", "metric", "method", "point", "ci_low", "ci_high", "rank"),
            ((phase, eps, metric, m, v["point"], *v["interval"], scores["rank"][m])
             for phase, eps, metric, scores in families for m, v in scores["metrics"].items())),
        "paired.csv": encode(
            ("phase", "epsilon", "metric", "method", "reference", "difference", "ci_low", "ci_high", "wins", "ties", "losses"),
            ((phase, eps, metric, m, ref, v["point"], *v["interval"], v["wins"], v["ties"], v["losses"])
             for phase, eps, metric, scores in families for ref, pairs in scores["pairs"].items() for m, v in pairs.items())),
        "per-game.csv": encode(
            ("phase", "epsilon", "metric", "game_id", "method", "score"),
            ((phase, eps, metric, g, m, v)
             for phase, eps, metric, scores in families for m, games in scores["by_game"].items()
             for g, v in games.items())),
        "population.csv": encode(
            ("game_id", "pre", "epoch35_rows", "public_requests", "primary", "nu"),
            ((g, v["pre"], v["epoch35_rows"], v["public_requests"], v["primary"], v["nu"])
             for g, v in report["coverage"]["per_game"].items())),
    }
