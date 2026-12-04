"""离线统计三种评价人口，统一使用现有概率计分。"""

from decimal import Decimal
from itertools import combinations
import math

from werewolf.tom.evaluation import probability_cell, uniform_prediction_rows
from werewolf.tom.protocol import bootstrap_indices
from werewolf.tom.scoring import game_macro_summary
from werewolf.artifact_io import sha256_bytes
from werewolf.tom_llm.common import require
from werewolf.tom_llm.experiment import row_keys
from werewolf.tom_llm.output import EPSILON, INVALID, POSITIVE, output_counts
from werewolf.tom_llm.prompt import SET_PROTOCOL

BOOTSTRAP = {"replicates": 10000, "confidence": .95, "seed": 1729,
             "unit": "game", "interval_method": "percentile_linear"}


def _mix(row, probability):
    p = [0. if j == row["observer"] else (1 - EPSILON) * x + EPSILON / 6
         for j, x in enumerate(probability)]
    return {**row, "probability": p,
            "non_self_log_probability": [math.log(p[j]) for j in range(7) if j != row["observer"]]}


def _coverage(rows, protocol):
    parsed = [r["prediction"] for r in rows]
    if protocol == SET_PROTOCOL:
        return output_counts(parsed, protocol=protocol)
    positive = [p for p in parsed if p["status"] == POSITIVE]
    zero_counts = [sum(Decimal(w).is_zero() for w in p["raw_values"]) for p in positive]
    return {**output_counts(parsed), "positive_sum_raw_zero_rows": sum(n > 0 for n in zero_counts),
            "positive_sum_raw_zero_coordinates": sum(zero_counts)}


def compare(primary, models, games, *, epoch35=False, contrasts=None, protocol=None):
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
        lookup = dict(zip(row_keys(records), records, strict=True))
        require(len(lookup) == len(records) and all(key in lookup for key in keys), "incomplete model row coverage")
        aligned = [lookup[key] for key in keys]
        probabilities = [row["prediction"]["probability"] for row in aligned]
        valid_masks[name] = [row["prediction"]["status"] != INVALID for row in aligned]
        if protocol != SET_PROTOCOL:
            positive_masks[name] = [row["prediction"]["status"] == POSITIVE for row in aligned]
        methods[name] = [_mix(row, p if p is not None else row["probability"])
                         for row, p in zip(uniform, probabilities, strict=True)]
        diagnostics[name] = {"public": _coverage(records, protocol), "primary": _coverage(aligned, protocol),
                             "nu": _coverage([r for r, q in zip(aligned, primary, strict=True)
                                              if sum(x > 0 for x in q["q"]) < 6], protocol)}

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
