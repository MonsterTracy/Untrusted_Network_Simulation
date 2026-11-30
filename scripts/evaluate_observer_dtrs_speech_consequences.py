"""评价冻结 Final-ToM 的发言后果、候选表示和结构化行动空间。"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import partial
from itertools import combinations
import json
from math import fsum
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import analyze_observer_dtrs_report_event as scoring  # noqa: E402
from scripts import analyze_observer_dtrs_speech_candidates as candidate_study  # noqa: E402
from scripts import analyze_observer_dtrs_team_event as development  # noqa: E402
from scripts import fit_observer_dtrs_report_event as frozen  # noqa: E402
from scripts import fit_observer_dtrs_report_state as probability_study  # noqa: E402
from scripts import observer_dtrs_speech_planning as planner_study  # noqa: E402
from werewolf.agents import prompt_template_v0  # noqa: E402
from werewolf.artifact_io import (  # noqa: E402
    canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, read_artifact_file, sha256_bytes,
)
from werewolf.backends import load_named_backends, resolve_backend  # noqa: E402
from werewolf.canonical_collection.game_bundle import _history_from_records  # noqa: E402
from werewolf.canonical_collection.public_history import PLAYER_IDS  # noqa: E402
from werewolf.canonical_collection.speech import (  # noqa: E402
    V1_ACTIONS, V1_SPEECH_PARSER_VERSION, V1_SPEECH_PROMPT_VERSION, V1SpeechAction,
)
from werewolf.development_publication import open_role_sidecar  # noqa: E402
from werewolf.observer_dtrs import report_state_probability as probability  # noqa: E402
from werewolf.observer_dtrs import report_state_decision as report_decision  # noqa: E402
from werewolf.observer_dtrs import speech_consequences as consequences  # noqa: E402
from werewolf.observer_dtrs import matrix_planner  # noqa: E402
from werewolf.observer_dtrs.speech_candidates import SPEECH_FUNCTIONS, parse_speech_candidates  # noqa: E402
from werewolf.runtime_config import normalize_runtime_config  # noqa: E402
from werewolf.speech import realization  # noqa: E402
from werewolf.speech.speech_perceiver import SpeechPerceiver  # noqa: E402
from werewolf.strategy import speech_planning  # noqa: E402
from werewolf.structured_history import plan_public_history, plan_structured_history  # noqa: E402
from werewolf.tom.dataset import belief_target  # noqa: E402
from werewolf.tom.protocol import BOOTSTRAP_VERSION, bootstrap_indices  # noqa: E402
from werewolf.tom.scoring import row_kl  # noqa: E402


ARTIFACT_TYPE = "observer_dtrs_speech_consequences"
DESTINATIONS = {name: frozen.DATA / "dtrs" / directory for name, directory in (
    ("factual", "speech-consequence-replay"), ("candidates", "speech-consequence-candidates"),
    ("schedule-only", "speech-consequence-schedule-only"),
    ("action-space", "speech-consequence-action-space"),
    ("planner", "speech-consequence-planner"),
)}
BOOTSTRAP_REPLICATES = probability_study.BOOTSTRAP_REPLICATES
ACTION_SPACE_PRE_COUNT = 30
# 固定发言者后的语法上界。两个无目标谓词各占一项。
V1_SINGLE_ACTION_SYNTAX_LIMIT = (len(V1_ACTIONS) - 2) * len(PLAYER_IDS) + 2


def read_candidate_study(path):
    if not path.is_file():
        raise FileNotFoundError(f"缺少既有固定样本的候选生成 JSONL：{path}")
    raw = path.read_bytes()
    plan, *records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if plan["type"] != "sample" or not records or records[0]["type"] != "settings":
        raise ValueError("需要含名单、设置和已执行生成记录的 JSONL")
    settings, *generated = records
    selected = plan["selected"]
    if not selected or len(selected) > 30 or len({candidate_study.pre_key(row) for row in selected}) != len(selected):
        raise ValueError("固定 PRE 名单必须为 1–30 个不同的机会")
    if len(selected) != len(generated):
        raise ValueError("候选记录与固定 PRE 名单数量不符")
    for entry, row in zip(selected, generated, strict=True):
        if row["type"] != "pre" or any(row.get(key) != value for key, value in entry.items()):
            raise ValueError("候选生成记录与固定 PRE 名单不符")
    return plan, settings, generated, sha256_bytes(raw)


def load_candidate_inputs(plan, publication):
    inputs, _ = load_candidate_population(plan, publication)
    return inputs


def load_candidate_population(plan, publication):
    """按固定名单重建 PRE，并保留同一次已核验读取的公开游戏。"""
    manifest = publication.manifest
    actual_source = {"publication_digest": publication.manifest_digest, "split_digest": frozen.SPLIT_DIGEST,
                     "fold_manifest_digest": manifest["development_fold_manifest_digest"],
                     "role_sidecar_digest": manifest["role_sidecar_digest"], "q_manifest_digest": frozen.Q_DIGEST}
    if plan["sources"] != actual_source or tuple(plan["folds"]) != development.SELECTION_FOLDS:
        raise ValueError("候选名单与冻结 Development 来源不符")
    ids = tuple(dict.fromkeys(row["game_id"] for row in plan["selected"]))
    selected_games = set(ids)
    batch = candidate_study.open_games(ids)
    loaded_ids = batch.public_view.game_ids
    if len(loaded_ids) != len(ids) or set(loaded_ids) != selected_games:
        raise ValueError("读取的人口与固定名单不符")
    teams = {(g.game_id, g.bundle_digest): tuple(s for s, role in g.role_assignment if role == "Werewolf")
             for g in open_role_sidecar(batch).games if g.game_id in selected_games}
    fold_of = {game_id: fold.fold_index for fold in batch.public_view.fold_manifest.folds for game_id in fold.game_ids}
    members = {g["game_id"]: g for g in manifest["development_games"] if g["game_id"] in selected_games}
    games = {game.game_id: game for game in batch.public_view.games}
    pres = {(game.game_id, pre.boundary_id): pre for game in games.values() for pre in game.authoritative_pre_prefixes}
    q_records = development._frozen_q(manifest, selected_games)
    selected = {}
    for row in plan["selected"]:
        key = candidate_study.pre_key(row)
        pre, member = pres[key], members[row["game_id"]]
        game = games[pre.game_id]
        team = teams[game.game_id, game.bundle_digest]
        if (game.bundle_digest != member["bundle_digest"] or fold_of[pre.game_id] not in development.SELECTION_FOLDS
                or candidate_study.opportunity(pre, team, fold=fold_of[pre.game_id], attempt_id=member["attempt_id"]) != row):
            raise ValueError(f"固定候选 PRE 与权威游戏或合法机会不符：{key}")
        selected[key] = pre, team, q_records.get(key)
    return selected, games


def load_perceiver(config_path):
    raw = config_path.read_bytes()
    config = normalize_runtime_config(yaml.safe_load(raw))
    parser = config["parser"]
    backend = resolve_backend(parser["backend"], load_named_backends(config, env_file=None, max_retries=0))
    return SpeechPerceiver(backend=backend, model_name=parser["model"]), {
        "runtime_config_sha256": sha256_bytes(raw), "backend": parser["backend"], "model": parser["model"],
        "prompt_version": V1_SPEECH_PROMPT_VERSION, "parser_version": V1_SPEECH_PARSER_VERSION,
    }


def bind_archived_candidates(row, inputs):
    pre, team, raw_q = inputs[candidate_study.pre_key(row)]
    q = candidate_study.bind_q(pre, raw_q)
    # 核对原调用消费了同一席位 Q、队伍与完整公开前缀。
    canonical = candidate_study.build_candidate_context(pre, team, q)
    if canonical_json_bytes(row["input"]) != canonical_json_bytes(canonical):
        raise ValueError(f"已生成候选的输入与冻结 PRE 不符：{pre.boundary_id}")
    batch = parse_speech_candidates(json.dumps({"topic": row["topic"], "candidates": row["candidates"]}),
                                    pre=pre, context=canonical, archived=True)
    return batch, team, q


def evaluate_candidates(generated, inputs, model, *, perceiver, predictor):
    results = []
    for row in generated:
        identity = {key: row[key] for key in (*development.PRE_IDENTITY, "attempt_id", "fold", "position", "alive_wolves")}
        if row["status"] != "ok":
            results.append({**identity, "status": row["status"], "error": row["error"], "candidates": []})
            continue
        batch, team, q = bind_archived_candidates(row, inputs)
        result = consequences.score_candidates(batch, team, q, model, perceiver=perceiver, predictor=predictor)
        results.append({**identity, "status": "evaluated", **result})
    return results


def ratio(n, d):
    return n / d if d else None


def _candidate_metrics(groups):
    counts = Counter()
    for candidates in groups:
        counts["candidates"] += len(candidates)
        parsed = [c for c in candidates if c["v1_status"] != "parser_error"]
        scores = [c["prediction"] for c in candidates if c["prediction"] is not None]
        counts["parse_success"] += len(parsed)
        counts["no_action"] += sum(c["v1_status"] == "no_action" for c in parsed)
        for a, b in combinations(parsed, 2):
            counts["parsed_pairs"] += 1
            counts["equal_v1_pairs"] += a["parse"]["normalized_actions"] == b["parse"]["normalized_actions"]
        counts["pres_two_model_inputs"] += len({p["model_input_digest"] for p in scores}) >= 2
        if len(scores) >= 2:
            counts["pres_two_scores"] += 1
            counts["pres_all_scores_tied"] += len({s["V_soc"] for s in scores}) == 1
    counts["pres"] = len(groups)
    return {**{name: counts[name] for name in ("pres", "candidates", "parse_success", "no_action", "parsed_pairs",
                                                "equal_v1_pairs", "pres_two_model_inputs", "pres_two_scores", "pres_all_scores_tied")},
            "parse_success_rate": ratio(counts["parse_success"], counts["candidates"]),
            "no_action_rate_given_success": ratio(counts["no_action"], counts["parse_success"]),
            "v1_pair_collision_rate": ratio(counts["equal_v1_pairs"], counts["parsed_pairs"]),
            "pres_two_model_inputs_rate": ratio(counts["pres_two_model_inputs"], counts["pres"]),
            "all_scores_tied_rate_given_two_scores": ratio(counts["pres_all_scores_tied"], counts["pres_two_scores"])}


def summarize_candidates(records):
    by_pre, examples, pair_counts = [], {}, {}
    for row in records:
        candidates = row["candidates"]
        scored = [c["prediction"]["V_soc"] for c in candidates if c["prediction"] is not None]
        by_pre.append({"game_id": row["game_id"], "boundary_id": row["boundary_id"], "scored_candidates": len(scored),
                       "V_soc_range": max(scored) - min(scored) if len(scored) >= 2 else None})
        for a, b in combinations((c for c in candidates if c["v1_status"] != "parser_error"), 2):
            pair = "/".join(sorted((a["function"], b["function"])))
            counts = pair_counts.setdefault(pair, {"pairs": 0, "equal_v1": 0})
            counts["pairs"] += 1
            actions = a["parse"]["normalized_actions"]
            if actions == b["parse"]["normalized_actions"]:
                counts["equal_v1"] += 1
                examples.setdefault(pair, {"game_id": row["game_id"], "boundary_id": row["boundary_id"],
                    "candidates": [{key: c[key] for key in ("function", "text", "addressee")} for c in (a, b)],
                    "shared_normalized_actions": actions})
    by_function = {}
    for function in SPEECH_FUNCTIONS:
        groups = [[c for c in row["candidates"] if c["function"] == function] for row in records]
        by_function[function] = _candidate_metrics([group for group in groups if group])
    return {"overall": _candidate_metrics([row["candidates"] for row in records]),
            "by_function": by_function,
            "pairs_by_function": {key: {**counts, "collision_rate": ratio(counts["equal_v1"], counts["pairs"])}
                                  for key, counts in pair_counts.items()},
            "by_pre": by_pre, "semantic_compression_examples": examples,
            "generation_statuses": dict(Counter(row["status"] for row in records))}


class ReplayGame:
    """一局的真实边界索引，只在离线对照和标签联结中使用。"""

    def __init__(self, game):
        self.history = game.public_event_stream
        self.annotations = {a.event_id: a for a in game.speech_annotations_v1}
        self.pres = {pre.public_event_history.events[-1].event_id: pre for pre in game.authoritative_pre_prefixes}

    def realized_speech(self, pre, *, require_success=True):
        prefix = pre.public_event_history.events
        events = self.history.events
        offset = len(prefix)
        if (events[:offset] != prefix or offset >= len(events) or events[offset].event_type != "public_speech"
                or events[offset].speaker != pre.current_speaker or events[offset].temporal_state != pre.public_temporal_state):
            raise ValueError(f"真实发言与权威 PRE 不匹配：{pre.boundary_id}")
        speech = events[offset]
        annotation = self.annotations[speech.event_id]
        if require_success and not annotation.is_successful:
            raise ValueError(f"Canonical 发言缺少成功 V1：{speech.event_id}")
        return speech, annotation

    def observed_boundary(self, pre, plan, speech, annotation):
        """只在原生紧邻后缀取切片，投票末位以真实阶段切换作为公开证据。"""
        events = self.history.events
        index = speech.event_index + 1
        if index >= len(events):
            return None, None, ("missing_immediate_public_boundary",)
        observed = events[index]
        marker = plan.marker
        if (observed.event_type, observed.speaker, observed.temporal_state.day, observed.temporal_state.phase.value) != (
                marker.token_type, marker.source, marker.day, marker.phase):
            return None, observed, ("immediate_public_marker_mismatch",)
        if marker.token_type == "phase_change":
            history = _history_from_records([event.to_record() for event in events[:index + 1]])
            actions = {item.event_id: item.actions for item in (*pre.v1_annotations, annotation)}
            actual = plan_public_history(history, actions, boundary_digest=history.digest)
            followup = None
        else:
            followup = self.pres.get(observed.event_id)
            if (followup is None or followup.game_id != pre.game_id or followup.current_speaker != marker.source
                    or followup.public_event_history.events != events[:index + 1]
                    or followup.alive_observer_ids != pre.alive_observer_ids or followup.step_index <= pre.step_index
                    or followup.v1_annotations != (*pre.v1_annotations, annotation)):
                return None, observed, ("missing_or_misbound_adjacent_pre",)
            actual = plan_structured_history(followup)
        return followup, observed, consequences.model_input_differences(plan.token_plan, actual)


def _combination_categories(actions):
    predicates = {a.action for a in actions}
    self_claims = {a.action for a in actions if a.subject == a.object}
    checks = {"check_as_non_werewolf", "check_as_werewolf"}
    roles = {"point_as_villager", "point_as_seer", "point_as_witch"}
    return [name for name, present in (
        ("role_claim_and_check", not self_claims.isdisjoint(roles) and not predicates.isdisjoint(checks)),
        ("self_defense_and_opposition", "point_as_non_werewolf" in self_claims
         and any(a.action == "oppose" and a.subject != a.object for a in actions)),
        ("support_and_vote_intent", {"support", "vote_intent"} <= predicates),
        ("accusation_and_vote_intent", {"point_as_werewolf", "vote_intent"} <= predicates),
    ) if present]


def _observed_action_references(game, pre, builder, score, evaluate, native_actions):
    """补充诊断只用该 PRE 实际发生的发言及其已有 V1。"""
    speech, annotation = game.realized_speech(pre, require_success=False)
    actions = annotation.actions
    observed = {"event_id": speech.event_id, "text": speech.raw_text, "annotation_digest": annotation.annotation_digest,
                "v1_status": annotation.status.value,
                "actions": [a.to_record() for a in actions] if annotation.is_successful else None}
    references = {"historical_speech": observed, "schedule_only": None, "observed_combination": None}
    if not annotation.is_successful:
        observed["reference_status"] = "parser_error"
        return references

    try:
        plan = builder.from_speech(speech.raw_text, actions)
    except consequences.ConsequenceCapacityError:
        observed["reference_status"] = "capacity_exceeded"
        return references
    _, marker, differences = game.observed_boundary(pre, plan, speech, annotation)
    observed.update(public_boundary_event_id=marker.event_id if marker is not None else None,
                    model_input_differences=differences)
    if differences:
        observed["reference_status"] = "unmatched_public_boundary"
        return references

    observed["reference_status"] = "verified"
    schedule = builder.from_speech(speech.raw_text, ())
    references["schedule_only"] = {"actions": [], **score(schedule)}
    if len(actions) > 1:
        combination = {"actions": observed["actions"], "categories": _combination_categories(actions), **score(plan)}
        components = [{**evaluate((action,)), "in_native_space": action in native_actions} for action in actions]
        combination["components"] = components
        component_values = [c["prediction"]["V_T"] for c in components if c["prediction"] is not None]
        combination["V_T_minus_best_component"] = (
            combination["prediction"]["V_T"] - max(component_values) if len(component_values) == len(actions) else None
        )
        references["observed_combination"] = combination
    return references


def _single_action_summary(candidates):
    scored = [(i, row["prediction"]) for i, row in enumerate(candidates) if row["prediction"] is not None]
    distribution = Counter(p["V_T"] for _, p in scored)
    best, worst = max(distribution, default=None), min(distribution, default=None)
    return {"candidate_count": len(candidates), "scored_count": len(scored), "complete": len(scored) == len(candidates),
            "valid_model_inputs": len({p["model_input_digest"] for _, p in scored}),
            "distinct_V_T": len(distribution), "V_T_counts": sorted(distribution.items()),
            "V_T_min": worst, "V_T_max": best, "V_T_range": best - worst if scored else None,
            "best_indices": [i for i, p in scored if p["V_T"] == best], "candidates": candidates}


def evaluate_action_space_pre(pre, team, matrix, model, *, game, predictor):
    """在同一合法 PRE 比较结构化单动作，另记空动作与实际历史参照。"""
    started = perf_counter()
    builder = consequences.ConsequencePlanBuilder(pre)
    speaker = pre.current_speaker
    # 普通阶段队列覆盖存活席位，PK 队列仅含本轮平票竞争者。
    vote_targets = [seat for seat in PLAYER_IDS if seat != speaker and seat in builder.speaker_order]
    native = tuple(V1SpeechAction(speaker, act.action, None if act.target is None else PLAYER_IDS[act.target - 1])
                   for act in prompt_template_v0.discussion_actions_for_speaker(
                       PLAYER_IDS.index(speaker) + 1, [PLAYER_IDS.index(seat) + 1 for seat in vote_targets]))
    historical = []
    for plan in speech_planning.generate_candidates(pre):
        payload = plan.public_payload()
        historical.append((payload, realization.expected_action(payload, speaker)))
    historical_actions = {action for _, action in historical}
    native_actions = set(native)

    contexts, current = consequences.current_exposure(pre, team, matrix, model)
    baseline = {**consequences.risk_diagnostics(current.observers), "V_T": 1 - current.mean_team_probability}
    forward_times, cache = [], {}
    forecast = partial(predictor.forecast, record_forward=forward_times.append)

    def score(plan):
        prediction = consequences.score_consequence_plan(plan, contexts, current, model, forecast, cache)
        prediction.update(consequences.risk_diagnostics(prediction["exposure"]["observers"]))
        prediction.update(V_T=prediction["V_soc"], G_T=prediction["V_soc"] - baseline["V_T"],
                          G_s=prediction["V_s"] - baseline["V_s"])
        return {"status": "predicted", "prediction": prediction}

    def evaluate(actions):
        serialized = [a.to_record() for a in actions]
        try:
            plan = builder.from_actions(actions)
        except consequences.ConsequenceCapacityError:
            return {"actions": serialized, "status": "capacity_exceeded", "prediction": None}
        return {"actions": serialized, **score(plan)}

    six = _single_action_summary([{"plan": payload, **evaluate((action,))} for payload, action in historical])
    six_calls, six_seconds = len(forward_times), fsum(forward_times)
    wide = _single_action_summary([evaluate((action,)) for action in native])
    single_calls, single_seconds = len(forward_times), fsum(forward_times)
    single_elapsed = perf_counter() - started
    none = evaluate(())
    references = _observed_action_references(game, pre, builder, score, evaluate, native_actions)

    return {
        "acting_wolf": speaker, "alive_wolf_ids": contexts[0].alive_wolf_ids, "observer_ids": tuple(current.observers),
        "day": pre.public_temporal_state.day, "phase": pre.public_temporal_state.phase.value,
        "alive_player_ids": pre.alive_observer_ids, "speaker_order": builder.speaker_order,
        "vote_intent_targets": vote_targets, "public_history": pre.public_event_history.to_records(),
        "current_exposure": asdict(current), "current_values": baseline,
        "v1_single_action_syntax_upper_bound": V1_SINGLE_ACTION_SYNTAX_LIMIT,
        "historical_six": six, "native_v1": wide,
        "single_action_overlap": {"shared": len(historical_actions & native_actions),
                                  "historical_six_only": len(historical_actions - native_actions),
                                  "native_v1_only": len(native_actions - historical_actions)},
        "native_minus_historical_best_V_T": (wide["V_T_max"] - six["V_T_max"]
                                              if wide["complete"] and six["complete"] else None),
        "hypothetical_none": {"v1_status": "hypothetical_no_action", **none}, **references,
        "timing": {"historical_six_forward_calls": six_calls, "historical_six_forward_seconds": six_seconds,
                   "single_action_forward_calls": single_calls, "single_action_forward_seconds": single_seconds,
                   "single_action_elapsed_seconds": single_elapsed,
                   "forward_calls": len(forward_times), "forward_seconds": fsum(forward_times),
                   "elapsed_seconds": perf_counter() - started},
    }


def evaluate_action_space(plan, generated, publication, model, predictor):
    inputs, games = load_candidate_population(plan, publication)
    replay = {game_id: ReplayGame(game) for game_id, game in games.items()}
    rows = []
    for entry, archived in zip(plan["selected"], generated, strict=True):
        pre, team, raw_q = inputs[candidate_study.pre_key(entry)]
        matrix = candidate_study.bind_q(pre, raw_q)
        result = evaluate_action_space_pre(pre, team, matrix, model, game=replay[pre.game_id], predictor=predictor)
        rows.append({**entry, "e5_generation_status": archived["status"], **result})
    return rows


def summarize_action_space(rows):
    def space_summary(name):
        spaces = [r[name] for r in rows]
        return {"candidates": sum(s["candidate_count"] for s in spaces),
                "complete_pres": sum(s["complete"] for s in spaces),
                "pres_with_distinct_values": sum(s["distinct_V_T"] > 1 for s in spaces)}

    gaps = [row["native_minus_historical_best_V_T"] for row in rows if row["native_minus_historical_best_V_T"] is not None]
    combinations = [r["observed_combination"] for r in rows if r["observed_combination"] is not None]
    combination_gaps = [r["V_T_minus_best_component"] for r in combinations if r["V_T_minus_best_component"] is not None]
    return {"pres": len(rows), "games": len({r["game_id"] for r in rows}),
            "v1_single_action_syntax_upper_bound": V1_SINGLE_ACTION_SYNTAX_LIMIT,
            "e5_generation_statuses": dict(Counter(r["e5_generation_status"] for r in rows)),
            "historical_six": space_summary("historical_six"), "native_v1": space_summary("native_v1"),
            "native_minus_historical_best_V_T": {"paired_pres": len(gaps), "positive_pres": sum(gap > 0 for gap in gaps),
                                                 "mean": ratio(fsum(gaps), len(gaps))},
            "observed_action_counts": dict(Counter(action[1] for r in rows
                                                    for action in (r["historical_speech"]["actions"] or ()))),
            "historical_reference_statuses": dict(Counter(r["historical_speech"]["reference_status"] for r in rows)),
            "historical_combinations": {
                "pres": len(combinations), "paired_pres": len(combination_gaps),
                "different_from_best_component_pres": sum(gap != 0 for gap in combination_gaps),
                "positive_pres": sum(gap > 0 for gap in combination_gaps),
                "mean_V_T_minus_best_component": ratio(fsum(combination_gaps), len(combination_gaps)),
                "categories": dict(Counter(category for r in combinations for category in r["categories"])),
            },
            "timing": {key: sum(r["timing"][key] for r in rows) for key in rows[0]["timing"]}}


def _paired_report(pre, followup, seat, report, report_id, attempt_id):
    if report is None:
        return "missing", None
    if ((report.game_id, report.attempt_id, report.boundary_id, report.prefix_digest, report.observer_id,
         report.observation_id, report.day, report.phase) != (pre.game_id, attempt_id, followup.boundary_id,
         followup.prefix_digest, seat, report_id, followup.public_temporal_state.day, followup.public_temporal_state.phase.value)
            or not report.observer_alive):
        return "invalid_or_misbound", None
    if report.status.value != "success":
        return report.status.value, None
    return "success", report.suspicion_support


@dataclass(frozen=True)
class ReplayRecord:
    data: dict

    @property
    def game_id(self):
        return self.data["game_id"]

    @property
    def sample_id(self):
        return self.game_id, self.data["boundary_id"]


def replay_speech(game, pre, team, reports, current_q, model, *, attempt_id, predictor, schedule_only=False,
                  teammate_head=None):
    contexts, current = consequences.current_exposure(pre, team, current_q, model)
    speech, annotation = game.realized_speech(pre)
    order = consequences.derive_public_phase_speaker_order(pre)
    last = order[-1] == pre.current_speaker
    record = {
        **{key: getattr(pre, key) for key in development.PRE_IDENTITY}, "attempt_id": attempt_id,
        "acting_wolf": pre.current_speaker, "alive_wolf_ids": contexts[0].alive_wolf_ids,
        "phase": contexts[0].phase, "position": "last" if last else "nonlast",
        "eligible_observers": len(contexts), "speech_event_id": speech.event_id, "speech_text": speech.raw_text,
        "v1_actions": [item.to_record() for item in annotation.actions], "reports": [], "prediction": None,
        "report_boundary": "immediate_vote_report_uncollected" if last else "adjacent_speech_pre",
        "input_verified": False,
    }
    try:
        plan = consequences.build_consequence_plan(pre, speech.raw_text, annotation.actions)
    except consequences.ConsequenceCapacityError:
        return ReplayRecord({**record, "status": "capacity_exceeded"})

    followup, observed, differences = game.observed_boundary(pre, plan, speech, annotation)
    record.update(public_boundary_event_id=observed.event_id if observed is not None else None,
                  followup_boundary_id=followup.boundary_id if followup is not None else None,
                  model_input_differences=differences, input_verified=not differences)
    if differences:
        return ReplayRecord({**record, "status": "unmatched_public_boundary"})

    forecast = predictor.forecast(plan)
    updated = consequences.consequence_exposure(contexts, plan, forecast.matrix, model)
    record.update(status="predicted", current_exposure=asdict(current),
                  prediction=consequences.forecast_record(plan, forecast, updated, current))
    if teammate_head is not None:
        features = consequences.consequence_features(contexts, plan, forecast.matrix)
        record["prediction"]["four_state_diagnostics"] = matrix_planner.post_diagnostics(
            features, updated.observers, teammate_head)
    if followup is None:
        return ReplayRecord(record)

    record["next_speaker_faction"] = "wolf" if followup.current_speaker in team else "non_wolf"
    linked = {link.observer_id: link.observation_id for link in followup.belief_observation_links}
    before_log = torch.as_tensor(current_q.values, dtype=torch.float64).log()
    modes = [("carry", current, before_log), ("updated", updated, forecast.log_q)]
    if schedule_only:
        # 保留发言事件及紧邻调度标记，仅移除本条发言的 V1 动作。
        exposure, scheduled, schedule_plan = updated, forecast, plan
        if annotation.actions:
            schedule_plan = consequences.build_consequence_plan(pre, speech.raw_text, ())
            scheduled = predictor.forecast(schedule_plan)
            exposure = consequences.consequence_exposure(contexts, schedule_plan, scheduled.matrix, model)
        record["schedule_model_input_digest"] = schedule_plan.model_input_digest
        modes.append(("schedule_only", exposure, scheduled.log_q))
    for ctx in contexts:
        seat = ctx.observer_id
        report_id = linked.get(seat)
        status, raw = _paired_report(pre, followup, seat, reports.get(report_id), report_id, attempt_id)
        row = {"observer_id": seat, "observation_id": report_id, "status": status}
        record["reports"].append(row)
        if raw is None:
            continue
        state = 2 if pre.current_speaker in raw else int(any(wolf in raw for wolf in ctx.alive_wolf_ids))
        ys, yT = int(state == 2), int(state != 0)
        col = PLAYER_IDS.index(seat)
        target, _ = belief_target(col, raw, status)
        target = target.to(torch.float64)
        row.update(state=state, ys=ys, yT=yT, successful_empty=not raw)
        for name, exposure, log_q in modes:
            p = exposure.observers[seat]
            row[name] = {"scores": {"team_brier": (p["pT"] - yT) ** 2,
                                    "speaker_brier": (p["ps"] - ys) ** 2,
                                    "joint_brier": .5 * sum((p[f"q{k}"] - int(state == k)) ** 2 for k in range(3)),
                                    "q_kl": float(row_kl(log_q[col], target))},
                         "probabilities": p}
    return ReplayRecord(record)


def evaluate_factual(model, predictor, *, schedule_only=False, epoch35_q=None, teammate_head=None):
    current_game = None

    def visit_game(fold, game, team, *, publication_digest, attempt_id):
        nonlocal current_game
        current_game = ReplayGame(game)

    def build_samples(pre, team, reports, q_record, *, attempt_id):
        q = development.bind_q(pre, q_record)
        return (replay_speech(current_game, pre, team, reports, q, model, attempt_id=attempt_id, predictor=predictor,
                              schedule_only=schedule_only, teammate_head=teammate_head),)

    options = {"epoch35_q": epoch35_q} if epoch35_q else {}
    parts, lineage = development.load_development((development.EVALUATION_FOLD,),
                                                  build_samples=build_samples, visit_game=visit_game, **options)
    return [row.data for row in parts[development.EVALUATION_FOLD]], lineage


def _support(records):
    predicted = [r for r in records if r["status"] == "predicted"]
    reports = [row for r in predicted for row in r["reports"]]
    statuses = Counter(row["status"] for row in reports)
    observers = sum(r["eligible_observers"] for r in records)
    scored = [r for r in predicted if any(row["status"] == "success" for row in r["reports"])]
    return {"games": len({r["game_id"] for r in records}), "legal_pres": len(records), "legal_observers": observers,
            "verified_public_boundaries": sum(r["input_verified"] for r in records),
            "predicted_pres": len(predicted), "adjacent_speech_pres": sum(bool(r["reports"]) for r in predicted),
            "immediate_reports_uncollected_observers": sum(r["eligible_observers"] for r in records if r["position"] == "last"),
            "successful_reports": statuses["success"], "report_statuses": dict(statuses),
            "supervision_coverage": ratio(statuses["success"], observers),
            "scored_pres": len(scored), "scored_games": len({r["game_id"] for r in scored}),
            "statuses": dict(Counter(r["status"] for r in records)),
            "alignment_exclusions": dict(Counter(reason for r in records for reason in r.get("model_input_differences", ())))}


def summarize_factual(records, *, replicates=BOOTSTRAP_REPLICATES, schedule_only=False):
    report = {"population": {"overall": _support(records), "by_phase_position_wolves": {
        f"{phase}/{position}/{wolves}": _support([r for r in records if (r["phase"], r["position"], len(r["alive_wolf_ids"]))
                                                    == (phase, position, wolves)])
        for phase in consequences.VOTE_PHASE for position in ("nonlast", "last") for wolves in (1, 2)}}, "scores": {}}
    rows = [(pre, row) for pre in records for row in pre["reports"] if row["status"] == "success"]
    if not rows:
        return report
    games = tuple(sorted({pre["game_id"] for pre, _ in rows}))
    positions = {game: i for i, game in enumerate(games)}
    by_game = np.asarray([positions[r["game_id"]] for r, _ in rows])
    weights = 1 / np.bincount(by_game, minlength=len(games))
    draws = bootstrap_indices(games, replicates, frozen.BOOTSTRAP_SEED)
    groups = {"overall": np.ones(len(rows), dtype=bool)}
    for phase in consequences.VOTE_PHASE:
        groups[f"phase/{phase}"] = np.asarray([r["phase"] == phase for r, _ in rows])
    for wolves in (1, 2):
        groups[f"wolves/{wolves}"] = np.asarray([len(r["alive_wolf_ids"]) == wolves for r, _ in rows])
    for faction in ("wolf", "non_wolf"):
        groups[f"next_speaker/{faction}"] = np.asarray([r["next_speaker_faction"] == faction for r, _ in rows])
    groups["report/empty"] = np.asarray([row["successful_empty"] for _, row in rows])
    groups["report/nonempty"] = ~groups["report/empty"]
    for name, mask in groups.items():
        selected = [rows[i] for i in np.flatnonzero(mask)]
        counts = np.bincount(by_game[mask], minlength=len(games))
        mass = weights @ counts
        entry = report["scores"][name] = {"rows": len(selected), "games": int(np.count_nonzero(counts)),
                                         "game_equal_mass": float(mass / len(games)), "metrics": None, "calibration": None}
        if not len(selected):
            continue
        entry["metrics"] = {}
        for metric in ("team_brier", "speaker_brier", "joint_brier", "q_kl"):
            modes = ("carry", "updated", "schedule_only") if schedule_only else ("carry", "updated")
            by_mode = {mode: np.bincount(by_game[mask], weights=[row[mode]["scores"][metric] for _, row in selected],
                                         minlength=len(games)) for mode in modes}
            before, after = by_mode["carry"], by_mode["updated"]
            entry["metrics"][metric] = {"carry": float(weights @ before / mass), "updated": float(weights @ after / mass),
                                       "improvement": float(weights @ (before - after) / mass),
                                       "paired_bootstrap": scoring.interval(scoring.bootstrap_ratio(before - after, counts, weights, draws))}
            if schedule_only:
                scheduled = by_mode["schedule_only"]
                entry["metrics"][metric]["schedule_only"] = float(weights @ scheduled / mass)
                for contrast, diff in (("carry_minus_schedule", before - scheduled), ("schedule_minus_full", scheduled - after)):
                    entry["metrics"][metric][contrast] = {
                        "improvement": float(weights @ diff / mass),
                        "paired_bootstrap": scoring.interval(scoring.bootstrap_ratio(diff, counts, weights, draws))}

        w = weights[by_game[mask]] / mass
        entry["calibration"] = {}
        events = {"pT": lambda state: state != 0, "ps": lambda state: state == 2,
                  **{f"q{k}": (lambda state, k=k: state == k) for k in range(3)}}
        for event, is_hit in events.items():
            binary = [SimpleNamespace(game_id=pre["game_id"], sample_id=(pre["game_id"], pre["boundary_id"], row["observer_id"]),
                                      y=int(is_hit(row["state"]))) for pre, row in selected]
            weight_map = frozen.probability_map(binary, w)
            entry["calibration"][event] = {mode: frozen.reliability(binary, frozen.probability_map(
                binary, (row[mode]["probabilities"][event] for _, row in selected)), weight_map) for mode in ("carry", "updated")}
    return report


def load_probability_model(path, publication):
    archive = open_artifact_envelope(path, expected_artifact_type=probability.ARTIFACT_TYPE,
                                     expected_schema_version=probability.ARTIFACT_TYPE)
    expected = {"publication_digest": publication.manifest_digest, "split_digest": frozen.SPLIT_DIGEST,
                "fold_manifest_digest": publication.manifest["development_fold_manifest_digest"],
                "q_manifest_digest": frozen.Q_DIGEST, "q_predictions_sha256": frozen.Q_SHA256}
    if any(archive.manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("第一层概率产物与固定 Development、Fold 或 Q 不匹配")
    model = probability.load_development_model(path)
    return model, {**expected, "probability_manifest_digest": archive.manifest_digest,
                   "method": model["method"], "lambda": model["lambda"]}


def load_epoch35_probability_model(path, *, expected_digest, capsule_digest):
    archive = open_artifact_envelope(path, expected_artifact_type=probability.ARTIFACT_TYPE,
                                     expected_schema_version=probability.ARTIFACT_TYPE)
    m = archive.manifest
    if (archive.manifest_digest != expected_digest or m["capsule_digest"] != capsule_digest
            or m["publication_digest"] != development.EPOCH35_PUBLICATION_DIGEST):
        raise ValueError("Epoch 35 Capsule、E1 或校准人口来源不符")
    model = probability.load_development_model(path)
    fields = ("publication_digest", "split_digest", "fold_manifest_digest", "q_manifest_digest",
              "q_predictions_sha256", "capsule_digest")
    return model, {**{name: m[name] for name in fields}, "probability_manifest_digest": archive.manifest_digest,
                   "method": model["method"], "lambda": model["lambda"]}


def verify_factual_population(rows, lineage):
    archive = open_artifact_envelope(DESTINATIONS["factual"], expected_artifact_type=ARTIFACT_TYPE,
                                     expected_schema_version=ARTIFACT_TYPE)
    if (archive.manifest["mode"] != "factual" or archive.manifest["probability_source"] != lineage["probability_source"]
            or archive.manifest["final_tom"]["capsule_digest"] != lineage["final_tom"]["capsule_digest"]):
        raise ValueError("Schedule-only 与已封存 E3 的概率模型或 Capsule 不匹配")

    def key(row):
        identity = tuple(row[field] for field in (*development.PRE_IDENTITY, "attempt_id", "status", "report_boundary"))
        reports = tuple((r["observer_id"], r["observation_id"], r["status"], r.get("state"), r.get("successful_empty"))
                        for r in row["reports"])
        return identity, row.get("public_boundary_event_id"), row.get("followup_boundary_id"), reports

    original = [key(json.loads(line)) for line in read_artifact_file(archive, "records.jsonl").splitlines()]
    if original != [key(row) for row in rows]:
        raise ValueError("Schedule-only 与已封存 E3 的公开边界或评分人口不匹配")
    return archive.manifest_digest


def load_planner_p1(path, plan, candidate_digest, lineage):
    """只对同一 E5 名单、E1 和 Capsule 读取 P1 原生单动作排名。"""
    archive = open_artifact_envelope(path, expected_artifact_type=ARTIFACT_TYPE,
                                     expected_schema_version=ARTIFACT_TYPE)
    manifest = archive.manifest
    if (manifest["mode"] != "action-space" or manifest["candidate_jsonl_sha256"] != candidate_digest
            or manifest["probability_source"] != lineage["probability_source"]
            or manifest["final_tom"]["capsule_digest"] != lineage["final_tom"]["capsule_digest"]):
        raise ValueError("P1 榜单与固定候选归档、E1 或 Capsule 不符")
    rows = [json.loads(line) for line in read_artifact_file(archive, "records.jsonl").splitlines()]
    if len(rows) != len(plan["selected"]) or any(
        any(row.get(key) != value for key, value in entry.items()) or not row["native_v1"]["complete"]
        or not row["native_v1"]["candidates"] for row, entry in zip(rows, plan["selected"], strict=True)
    ):
        raise ValueError("P1 榜单须按原固定名单提供完整的原生单动作记录")
    return {candidate_study.pre_key(row): row for row in rows}, archive.manifest_digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    factual = commands.add_parser("factual", help="回放冻结 Development Fold 4 的真实发言")
    schedule = commands.add_parser("schedule-only", help="对已封存的 E3 人口比较调度及完整发言")
    candidates = commands.add_parser("candidates", help="读取已经生成的固定样本候选")
    action_space = commands.add_parser("action-space", help="在原 E5 固定 PRE 上诊断结构化行动空间")
    planner = commands.add_parser("planner", help="在原 E5 固定 PRE 上比较认知条件发言规划")
    for command in (factual, candidates, schedule, action_space, planner):
        command.add_argument("--capsule", type=Path, required=True)
        command.add_argument("--capsule-digest", required=True)
        command.add_argument("--probability-artifact", type=Path, default=probability_study.DESTINATION)
    schedule.add_argument("--epoch35-q", type=Path)
    schedule.add_argument("--q-digest")
    schedule.add_argument("--probability-digest")
    schedule.add_argument("--teammate-artifact", type=Path)
    schedule.add_argument("--teammate-digest")
    schedule.add_argument("--output", type=Path)
    candidates.add_argument("--candidate-jsonl", type=Path, required=True)
    candidates.add_argument("--runtime-config", type=Path, required=True)
    action_space.add_argument("--candidate-jsonl", type=Path, required=True)
    planner.add_argument("--candidate-jsonl", type=Path, required=True)
    planner.add_argument("--runtime-config", type=Path, required=True)
    planner.add_argument("--p1-artifact", type=Path, default=DESTINATIONS["action-space"])
    planner.add_argument("--risk-artifact", type=Path, default=frozen.DATA / "dtrs/report-state-risk")
    args = parser.parse_args(argv)

    started = perf_counter()
    epoch35 = args.mode == "schedule-only" and args.epoch35_q is not None
    if args.mode == "schedule-only":
        explicit = (args.epoch35_q, args.q_digest, args.probability_digest, args.teammate_artifact,
                    args.teammate_digest, args.output)
        if any(explicit) and not all(explicit):
            parser.error("Epoch 35 replay requires Q and its digest, an E1 digest, teammate path/digest and --output")
    if epoch35:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        torch.set_num_threads(1)
        predictor = consequences.Epoch35SpeechConsequencePredictor(
            args.capsule, expected_manifest_digest=args.capsule_digest)
        model, probability_source = load_epoch35_probability_model(
            args.probability_artifact, expected_digest=args.probability_digest, capsule_digest=args.capsule_digest)
        if probability_source["q_manifest_digest"] != args.q_digest:
            raise ValueError("Epoch 35 回放 Q 不是 E1 校准时使用的 Q")
        head = matrix_planner.epoch35_teammate(
            args.teammate_artifact, expected_digest=args.teammate_digest,
            e1_digest=args.probability_digest, capsule_digest=args.capsule_digest)
        rows, development_source = evaluate_factual(model, predictor, schedule_only=True,
                                                   epoch35_q=(args.epoch35_q, args.q_digest), teammate_head=head)
        lineage = {"probability_source": probability_source, "final_tom": predictor.identity,
                   "teammate_manifest_digest": args.teammate_digest}
        results = {"scope": "epoch35_calibration_fold4_factual_replay", "source": development_source,
                   "final_tom_training_population": {"games": 4500, "validation_games": 300,
                                                     "publication_digest": frozen.PUBLICATION_DIGEST},
                   "primary_metric": "team_brier", "elapsed_seconds": perf_counter() - started,
                   **summarize_factual(rows, schedule_only=True)}
        sources = (Path(__file__).resolve(), Path(consequences.__file__).resolve(),
                   Path(probability.__file__).resolve(), Path(matrix_planner.__file__).resolve())
        result = publish_artifact(args.output, manifest_fields={
            "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": args.output.name,
            "mode": "schedule-only", **lineage,
            "source_sha256": {str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in sources},
        }, files={"results.json": canonical_json_bytes({**lineage, **results}), "records.jsonl": canonical_jsonl_bytes(rows)})
        print(json.dumps({"path": str(result.path), "manifest_digest": result.manifest_digest, "records": len(rows),
                          "elapsed_seconds": results["elapsed_seconds"]}), flush=True)
        return
    destination = DESTINATIONS[args.mode]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"已有发言后果评价产物：{destination}")
    if args.mode in ("candidates", "action-space", "planner"):
        plan, settings, generated, candidate_digest = read_candidate_study(args.candidate_jsonl)
        if args.mode != "candidates" and len(generated) != ACTION_SPACE_PRE_COUNT:
            raise ValueError(f"行动空间诊断需要原 E5 的全部 {ACTION_SPACE_PRE_COUNT} 个固定 PRE")
    publication = open_artifact_envelope(frozen.DEVELOPMENT, expected_artifact_type=frozen.PUBLICATION_TYPE,
                                         expected_schema_version=frozen.PUBLICATION_VERSION)
    if publication.manifest_digest != frozen.PUBLICATION_DIGEST or publication.manifest["split_manifest_digest"] != frozen.SPLIT_DIGEST:
        raise ValueError("冻结 Development 或 Split 不匹配")
    model, probability_source = load_probability_model(args.probability_artifact, publication)
    torch.set_num_threads(1)
    predictor = consequences.SpeechConsequencePredictor(args.capsule, expected_manifest_digest=args.capsule_digest,
                                                         expected_scope="PINNED_FINAL_INFERENCE_UNQUALIFIED", device="cpu")

    lineage = {"probability_source": probability_source, "final_tom": predictor.identity}
    sources = [Path(__file__).resolve(), Path(consequences.__file__).resolve(), Path(probability.__file__).resolve()]
    extra_files = {}
    if args.mode in ("factual", "schedule-only"):
        scheduled = args.mode == "schedule-only"
        rows, development_source = evaluate_factual(model, predictor, schedule_only=scheduled)
        if scheduled:
            lineage["factual_manifest_digest"] = verify_factual_population(rows, lineage)
        # PINNED Capsule 的 Final-ToM 训练合同对应早期 1500 局 Development。
        results = {"scope": "development_fold4_schedule_only" if scheduled else "development_fold4_factual_replay",
                   "source": development_source,
                   "final_tom_training_population": {"partition": "all_development", "games": 1500,
                                                     "observer_population": "non_wolf_alive",
                                                     "publication_digest": predictor.identity["origin"]["publication_digest"]},
                   "primary_metric": "team_brier", "bootstrap": {"unit": "game", "version": BOOTSTRAP_VERSION,
                        "replicates": BOOTSTRAP_REPLICATES, "seed": frozen.BOOTSTRAP_SEED},
                   **summarize_factual(rows, schedule_only=scheduled)}
    elif args.mode == "action-space":
        rows = evaluate_action_space(plan, generated, publication, model, predictor)
        lineage["candidate_jsonl_sha256"] = candidate_digest
        results = {"scope": "fixed_e5_pre_hypothetical_structured_actions", "source": plan["sources"],
                   "primary_metric": "V_T", **summarize_action_space(rows),
                   "elapsed_before_publish_seconds": perf_counter() - started}
        sources.extend(Path(module.__file__).resolve() for module in (prompt_template_v0, speech_planning, realization))
    elif args.mode == "planner":
        review = planner_study.sample_for_review(plan)
        rule = report_decision.load_shared_rule(
            args.risk_artifact, probability_manifest_digest=probability_source["probability_manifest_digest"])
        if rule.thresholds != planner_study.THRESHOLDS or model["method"] != probability.MULTINOMIAL:
            raise ValueError("P2 使用已指定的 E1 Masked Multinomial 和 E2 冻结共享阈值")
        p1, p1_digest = load_planner_p1(args.p1_artifact, plan, candidate_digest, lineage)
        inputs = load_candidate_inputs(plan, publication)
        agent, settings = candidate_study.load_agent(args.runtime_config)
        perceiver, parser_source = load_perceiver(args.runtime_config)
        rows, blinded = planner_study.evaluate(plan, inputs, review, p1, model, rule,
                                              bind_q=candidate_study.bind_q, agent=agent,
                                              perceiver=perceiver, predictor=predictor)
        lineage.update(candidate_jsonl_sha256=candidate_digest, p1_manifest_digest=p1_digest,
                       risk_manifest_digest=rule.rule_manifest_digest)
        results = {"scope": "fixed_e5_pre_planner_pilot", "source": plan["sources"], "primary_metric": "V_T",
                   "thresholds": rule.thresholds.to_record(), "review_sample": review, "parser": parser_source,
                   "generator": {key: settings[key] for key in ("profile", "backend", "model", "runtime_config_sha256",
                                 "temperature", "max_tokens", "max_retries", "chat_template_kwargs", "source_sha256")},
                   **planner_study.summarize(rows), "elapsed_before_publish_seconds": perf_counter() - started}
        extra_files["blind_review.jsonl"] = canonical_jsonl_bytes(blinded)
        sources.extend(Path(module.__file__).resolve() for module in (planner_study, prompt_template_v0, report_decision))
    else:
        inputs = load_candidate_inputs(plan, publication)
        perceiver, parser_source = load_perceiver(args.runtime_config)
        rows = evaluate_candidates(generated, inputs, model, perceiver=perceiver, predictor=predictor)
        results = {"scope": "fixed_candidate_representation", "candidate_jsonl_sha256": candidate_digest,
                   "candidate_settings": settings, "parser": parser_source, **summarize_candidates(rows)}

    result = publish_artifact(destination, manifest_fields={
        "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": destination.name,
        "mode": args.mode, **lineage,
        "source_sha256": {str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in sources},
    }, files={"results.json": canonical_json_bytes({**lineage, **results}), "records.jsonl": canonical_jsonl_bytes(rows),
              **extra_files})
    output = {"path": str(destination), "manifest_digest": result.manifest_digest, "records": len(rows)}
    if args.mode in ("action-space", "planner"):
        output["elapsed_seconds"] = perf_counter() - started
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
