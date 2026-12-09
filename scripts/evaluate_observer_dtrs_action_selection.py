"""E5 离线评价、候选依据诊断及认知条件发言的在线执行。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial
from itertools import combinations
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import analyze_observer_dtrs_report_state_risk as risk_study  # noqa: E402
from scripts import analyze_observer_dtrs_speech_candidates as generation  # noqa: E402
from scripts import evaluate_observer_dtrs_speech_consequences as replay  # noqa: E402
from scripts import fit_observer_dtrs_cognitive_value as cognitive_study  # noqa: E402
from scripts import fit_observer_dtrs_report_state as probability_study  # noqa: E402
from werewolf.agents.llm_agent import GameplayActionValidationError  # noqa: E402
from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, sha256_bytes  # noqa: E402
from werewolf.backends import BackendError  # noqa: E402
from werewolf.backends.openai_compatible import model_request_context  # noqa: E402
from werewolf.observer_dtrs import action_selection, cognitive_value, report_state_decision, report_state_probability  # noqa: E402
from werewolf.observer_dtrs import speech_consequences  # noqa: E402
from werewolf.tom.protocol import bootstrap_indices  # noqa: E402


ARTIFACT_TYPE = "observer_dtrs_action_selection"
DESTINATIONS = {"compare": replay.frozen.DATA / "dtrs" / "speech-action-selection",
                "diagnose": replay.frozen.DATA / "dtrs" / "speech-basis-diagnostic"}


def verify_once(batch, team, agent):
    pre = batch.pre
    requests = []
    try:
        with model_request_context(requests, step=pre.step_index, seat=int(pre.current_speaker.removeprefix("player")),
                                   method="speech_candidate_bases", phase=pre.public_temporal_state.phase.value):
            verdict = agent.verify_speech_candidate_bases(batch, known_wolf_ids=team)
    except (BackendError, GameplayActionValidationError) as error:
        verdict = action_selection.undetermined_bases(batch, str(error))
        verdict["error"] = generation.error_detail(error)
    if requests:
        fields = ("status", "response_received", "finish_reason", "sdk_retries", "input_tokens", "output_tokens")
        verdict["request"] = {name: requests[0][name] for name in fields}
    return verdict


def compare_pre(batch, team, q, verdict, *, model, rule, cognitive, cognitive_c0, perceiver, predictor):
    panel = report_state_probability.predict_pre(batch.pre, team, q, model)
    social = speech_consequences.score_candidates(batch, team, q, model, perceiver=perceiver, predictor=predictor)
    information = cognitive.predict_candidates(batch, team, q)
    return action_selection.compare_actions(batch, panel, rule, verdict, social, information,
                                            cognitive_c0=cognitive_c0.predict_candidates(batch, team, q))


def evaluate_records(generated, inputs, agent, *, compare=None):
    rows = []
    for row in generated:
        identity = {key: row[key] for key in (*action_selection.PRE_FIELDS, "attempt_id", "fold", "position", "alive_wolves")}
        if row["status"] != "ok":
            rows.append({**identity, "status": row["status"], "error": row["error"], "candidate_count": 0, "candidates": []})
            continue
        batch, team, q = replay.bind_archived_candidates(row, inputs)
        if compare is not None and not action_selection.has_declarations(batch):
            rows.append({**identity, "status": "declarations_missing", "candidate_count": len(batch.candidates),
                         "candidates": [asdict(candidate) for candidate in batch.candidates]})
            continue
        verdict = verify_once(batch, team, agent)
        if compare is None:
            rows.append({**identity, "status": "basis_diagnostic", "topic": batch.topic,
                         "candidate_count": len(batch.candidates), "candidates": [asdict(c) for c in batch.candidates],
                         "candidate_basis_verification": verdict})
        elif "error" in verdict:
            rows.append({**identity, "status": "verification_failed", "candidate_count": len(batch.candidates),
                         "candidates": [asdict(c) for c in batch.candidates], "candidate_basis_verification": verdict})
        else:
            rows.append({**identity, **compare(batch, team, q, verdict)})
    return rows


def score_premises(candidate, states):
    """评分对象是获证且被选中的显式前提，缺失报告保留未知。"""
    premises = []
    directions = defaultdict(set)
    for premise in candidate["required_premises"]:
        seat, event, sign = (premise[key] for key in ("observer_id", "event", "direction"))
        state = states.get(seat)
        hit = state == 2 if event == "speaker_hit" else state != 0
        wrong = None if state is None else hit != (sign == action_selection.POS)
        premises.append({**premise, "wrong": wrong})
        directions[seat].add((event, sign))
    np_scores = [{"observer_id": seat, "wrong": None if states.get(seat) is None else states[seat] != 1}
                 for seat, adopted in directions.items()
                 if {("speaker_hit", action_selection.NEG), ("team_hit", action_selection.POS)} <= adopted]
    wrong = [premise["wrong"] for premise in premises]
    return {"premises": premises, "np": np_scores,
            "wrong_action": True if True in wrong else None if None in wrong else False}


def score_after_selection(rows, inputs):
    selected = {}
    for row in rows:
        indices = {arm["selected_index"] for arms in row.get("by_delta", {}).values() for arm in arms.values()}
        if indices - {None}:
            selected[generation.pre_key(row)] = row, indices - {None}
    if not selected:
        return
    games = defaultdict(list)
    for key in selected:
        games[key[0]].append(key)
    for game in generation.open_games(tuple(games)).public_view.games:
        reports = {report.observation_id: report for report in game.belief_observations}
        if len(reports) != len(game.belief_observations):
            raise ValueError("选中行动的评分游戏具有重复报告标识")
        for key in games.pop(game.game_id):
            row, indices = selected[key]
            pre, team, q_record = inputs[key]
            samples = probability_study.pre_samples(pre, team, reports, q_record, attempt_id=row["attempt_id"])
            states = {sample.context.observer_id: sample.state for sample in samples}
            row["selected_premise_scores"] = {str(i): score_premises(row["candidates"][i], states) for i in sorted(indices)}
    if games:
        raise ValueError("选中行动的评分游戏未完整读取")


def _premise_risk(entries):
    # entries 为 (游戏, 单项基础权重, 是否错误)，仅有实报的项进入风险分母。
    scored = [(game, weight, wrong) for game, weight, wrong in entries if wrong is not None]
    errors = [(game, weight) for game, weight, wrong in scored if wrong]
    mass = fsum(weight for _, weight, _ in scored)
    error_mass = fsum(weight for _, weight in errors)
    return {"adopted": len(entries), "adopted_games": len({game for game, _, _ in entries}),
            "scored": len(scored), "unknown": len(entries) - len(scored),
            "errors": len(errors), "support_games": len({game for game, _, _ in scored}),
            "error_games": len({game for game, _ in errors}), "scored_weight": mass,
            "error_weight": error_mass, "risk": replay.ratio(error_mass, mass)}


def _weighted_mean(entries):
    supported = [(weight, value) for weight, value in entries if value is not None]
    return {"pres": len(supported),
            "mean": replay.ratio(fsum(w * v for w, v in supported), fsum(w for w, _ in supported))}


def _value_diagnostics(rows):
    counts = Counter()
    ranges = {key: [] for key in ("V_info_C0", "V_info")}
    gain_support = {mode: Counter() for mode in ("C0", "C1")}
    for row in rows:
        candidates = row["candidates"]
        for key in ranges:
            values = [c[key] for c in candidates]
            if len(values) >= 2 and None not in values:
                ranges[key].append(max(values) - min(values))
        for candidate in candidates:
            for mode, key in (("C0", "information_observers_C0"), ("C1", "information_observers")):
                for observer in candidate[key].values():
                    gain = observer["g"]
                    gain_support[mode]["observer_rows"] += 1
                    gain_support[mode]["defined"] += gain is not None
                    gain_support[mode]["negative"] += gain is not None and gain < 0
        for a, b in combinations(candidates, 2):
            if a["V_info"] is None or b["V_info"] is None:
                continue
            direction = np.sign(b["V_info"] - a["V_info"])
            if a["V_info_C0"] is not None and b["V_info_C0"] is not None:
                counts["common_rank_pairs"] += 1
                counts["rank_agreement_pairs"] += direction == np.sign(b["V_info_C0"] - a["V_info_C0"])
                counts["c0_tied_pairs"] += a["V_info_C0"] == b["V_info_C0"]
                counts["c1_tied_pairs"] += a["V_info"] == b["V_info"]
            opportunity, negative, other = [], [], []
            for seat, first in a["information_observers"].items():
                second = b["information_observers"][seat]
                first_gain = first["pi_K_used"] * first["g"]
                second_gain = second["pi_K_used"] * second["g"]
                mean_gain = (first_gain + second_gain) / 2
                component = (second["pi_O"] - first["pi_O"]) * mean_gain
                opportunity.append(component)
                if mean_gain < 0:
                    negative.append(component)
                other.append((first["pi_O"] + second["pi_O"]) * (second_gain - first_gain) / 2)
            o, n, rest = map(fsum, (opportunity, negative, other))
            counts["supported_c1_pairs"] += 1
            counts["opportunity_changed_pairs"] += o != 0
            counts["opportunity_rank_changed_pairs"] += o != 0 and direction != np.sign(rest)
            counts["negative_opportunity_changed_pairs"] += n != 0
            counts["negative_opportunity_rank_changed_pairs"] += n != 0 and direction != np.sign(rest + (o - n))
    return {"counts": {key: int(value) for key, value in counts.items()},
            "gain_support": {mode: dict(support) for mode, support in gain_support.items()}, "range_by_method": {
        key: {"pres": len(values), "nonzero_pres": sum(value > 0 for value in values),
              "mean": replay.ratio(fsum(values), len(values)), "max": max(values, default=None)}
        for key, values in ranges.items()}}


def _chosen(row, delta, method):
    index = row.get("by_delta", {}).get(delta, {}).get(method, {}).get("selected_index")
    if index is None:
        return None
    return row["candidates"][index], row["selected_premise_scores"][str(index)]


def _summarize_arm(planned, delta, method):
    outcomes = Counter()
    premises, joint = defaultdict(list), []
    values = defaultdict(list)
    feasible_pres = feasible = selected = uses_premise = wrong = known = unknown = 0
    wrong_mass = known_mass = selected_mass = adopted_mass = planned_mass = feasible_mass = 0.
    for row, weight in planned:
        planned_mass += weight
        arm = row.get("by_delta", {}).get(delta, {}).get(method)
        outcomes[arm["status"] if arm else row["status"]] += 1
        if arm:
            feasible_pres += arm["feasible_count"] > 0
            feasible_mass += weight * (arm["feasible_count"] > 0)
            feasible += arm["feasible_count"]
            values["constraint_social_loss"].append((weight, arm["constraint_social_loss"]))
        chosen = _chosen(row, delta, method)
        if chosen is None:
            continue
        candidate, score = chosen
        selected += 1
        selected_mass += weight
        uses_premise += bool(score["premises"])
        adopted_mass += weight * bool(score["premises"])
        action_error = score["wrong_action"]
        wrong += action_error is True
        unknown += action_error is None
        known += action_error is not None
        wrong_mass += weight * (action_error is True)
        known_mass += weight * (action_error is not None)
        observation_weight = weight / len(row["observer_ids"])
        for premise in score["premises"]:
            direction = (premise["event"], premise["direction"])
            premises[direction].append((row["game_id"], observation_weight / 2, premise["wrong"]))
        joint.extend((row["game_id"], observation_weight, entry["wrong"]) for entry in score["np"])
        values["social_sacrifice"].append((weight, arm["used_delta"]))
        values["gap_to_common_social_best"].append((weight, arm["gap_to_basis_certified_best"]))
        for key in ("V_soc", "V_info", "V_info_C0"):
            values[key].append((weight, candidate[key]))
    generated = sum(row["candidate_count"] for row, _ in planned)
    legal = sum(row.get("certified_candidate_count", 0) for row, _ in planned)
    return {"outcomes": dict(outcomes), "feasible_pres": feasible_pres, "feasible_candidates": feasible,
            "candidate_feasibility": replay.ratio(feasible, generated),
            "candidate_feasibility_given_certified": replay.ratio(feasible, legal),
            "pre_feasibility": replay.ratio(feasible_pres, len(planned)),
            "pre_feasibility_game_equal": replay.ratio(feasible_mass, planned_mass),
            "selected_pres": selected, "selection_success": replay.ratio(selected, len(planned)),
            "selection_success_game_equal": replay.ratio(selected_mass, planned_mass),
            "premises": _premise_risk([entry for entries in premises.values() for entry in entries]),
            "directions": {f"{event}/{sign}": _premise_risk(premises[event, sign])
                           for event in report_state_decision.EVENTS for sign in ("NEG", "POS")},
            "np": _premise_risk(joint),
            "actions": {"wrong_known": wrong, "scored": known, "unknown": unknown, "adopted": uses_premise,
                        "no_predictive_premise": selected - uses_premise,
                        "adopted_rate_given_selected": replay.ratio(adopted_mass, selected_mass),
                        "no_predictive_premise_rate_given_selected": replay.ratio(selected_mass - adopted_mass, selected_mass),
                        "wrong_rate_given_scored": replay.ratio(wrong_mass, known_mass),
                        "observed_wrong_rate_per_planned_pre": replay.ratio(wrong_mass, planned_mass)},
            "social_and_information": {key: _weighted_mean(entries) for key, entries in values.items()}}


def _summarize_pair(planned, delta, first, second, games, draws):
    paired = []
    for row, weight in planned:
        left, right = (_chosen(row, delta, method) for method in (first, second))
        if left is not None and right is not None:
            paired.append((row["game_id"], weight, left, right))
    different = [weight for _, weight, left, right in paired if left[0]["index"] != right[0]["index"]]
    result = {"joint_selected_pres": len(paired), "different_pres": len(different),
              "selection_disagreement": replay.ratio(len(different), len(paired)),
              "selection_disagreement_game_equal": replay.ratio(fsum(different), fsum(row[1] for row in paired))}
    for metric in ("wrong_premises_reduction", "wrong_action_reduction", "c1_information_increase", "social_value_loss"):
        numerator, denominator = defaultdict(float), defaultdict(float)
        support = 0
        for game, weight, (a, a_score), (b, b_score) in paired:
            if metric == "wrong_premises_reduction":
                x, y = ([p["wrong"] for p in score["premises"]] for score in (a_score, b_score))
                difference = None if None in x or None in y else sum(x) - sum(y)
            elif metric == "wrong_action_reduction":
                x, y = a_score["wrong_action"], b_score["wrong_action"]
                difference = None if x is None or y is None else int(x) - int(y)
            elif metric == "c1_information_increase":
                difference = None if a["V_info"] is None or b["V_info"] is None else b["V_info"] - a["V_info"]
            else:
                difference = a["V_soc"] - b["V_soc"]
            if difference is not None:
                numerator[game] += weight * difference
                denominator[game] += weight
                support += 1
        n, d = (np.asarray([values.get(g, 0.) for g in games]) for values in (numerator, denominator))
        result[metric] = {"pres": support, "games": len(denominator),
                          "mean": replay.ratio(float(n.sum()), float(d.sum())),
                          "paired_bootstrap": replay.scoring.interval(
                              replay.scoring.bootstrap_ratio(n, d, np.ones(len(games)), draws))}
    return result


def summarize(rows, *, compare=False):
    verdicts = [basis for row in rows for basis in row.get("candidate_basis_verification", {}).get("candidates", ())]
    paired = [row for row in rows if "by_delta" in row]
    counts = Counter(basis["status"] for basis in verdicts)
    result = {"pres": len(rows), "shared_candidates": sum(row["candidate_count"] for row in rows),
              "pre_statuses": dict(Counter(row["status"] for row in rows)), "audited_candidates": len(verdicts),
              "determinate_candidates": len(verdicts) - counts["undetermined"],
              "basis_statuses": dict(counts), "undetermined_rate": replay.ratio(counts["undetermined"], len(verdicts)),
              "paired_pres": len(paired)}
    if compare:
        sizes = Counter(row["game_id"] for row in rows)
        games = tuple(sorted(sizes))
        planned = [(row, 1 / sizes[row["game_id"]]) for row in rows]
        replicates, seed = probability_study.BOOTSTRAP_REPLICATES, replay.frozen.BOOTSTRAP_SEED
        draws = bootstrap_indices(games, replicates, seed)
        result.update(planned_games=len(games), generated_pres=sum(row["candidate_count"] > 0 for row in rows),
                      verified_pres=sum("candidate_basis_verification" in row and row["status"] != "verification_failed"
                                        for row in rows),
                      certified_legal_pres=sum(row.get("certified_candidate_count", 0) > 0 for row in rows),
                      declared_independent_pres=sum(any("required_premises" in c and not c["required_premises"]
                                                       for c in row["candidates"]) for row in rows),
                      certified_independent_pres=sum(bool(row.get("certified_independent_indices")) for row in rows),
                      methods=action_selection.ARMS, value_diagnostics=_value_diagnostics(paired),
                      weighting={"action": "equal_game_then_equal_planned_pre",
                                 "premise": "action_weight_divided_by_eligible_observers_and_two_events",
                                 "np": "action_weight_divided_by_eligible_observers"},
                      bootstrap={"unit": "planned_game", "seed": seed, "replicates": replicates})
        result["by_delta"] = {
            delta: {"methods": {name: _summarize_arm(planned, delta, name) for name in action_selection.ARMS},
                    "pairs": {f"{a}/{b}": _summarize_pair(planned, delta, a, b, games, draws)
                              for a, b in combinations(action_selection.ARMS, 2)}}
            for delta in action_selection.E5_DELTAS
        }
    return result


def _social_speech_models(args, publication, *, load_rule=True):
    model, source = replay.load_probability_model(args.probability_artifact, publication)
    rule = (report_state_decision.load_shared_rule(args.risk_artifact,
                                                   probability_manifest_digest=source["probability_manifest_digest"])
            if load_rule else None)
    torch.set_num_threads(1)
    predictor = speech_consequences.SpeechConsequencePredictor(args.capsule, expected_manifest_digest=args.capsule_digest,
                                                               expected_scope="PINNED_FINAL_INFERENCE_UNQUALIFIED", device="cpu")
    return {"model": model, "rule": rule, "predictor": predictor}, {
        "probability_source": source, "risk_manifest_digest": None if rule is None else rule.rule_manifest_digest, "final_tom": predictor.identity,
    }


def _decision_models(args, publication):
    components, sources = _social_speech_models(args, publication)
    active = cognitive_value.load_predictor(args.cognitive_artifact, args.probability_artifact)
    archive = open_artifact_envelope(args.cognitive_artifact, expected_artifact_type=cognitive_value.ARTIFACT_TYPE,
                                     expected_schema_version=cognitive_value.ARTIFACT_TYPE)
    return {**components, "cognitive": active}, {**sources, "cognitive_manifest_digest": archive.manifest_digest}


def _comparison(args, publication):
    components, sources = _decision_models(args, publication)
    perceiver, parser_identity = replay.load_perceiver(args.runtime_config)
    c0 = cognitive_value.load_predictor(args.cognitive_artifact, args.probability_artifact, method="C0")
    return partial(compare_pre, perceiver=perceiver, cognitive_c0=c0, **components), {
        **sources, "candidate_parser": parser_identity, "delta_grid": action_selection.E5_DELTAS}


def _frozen_publication():
    frozen = replay.frozen
    publication = open_artifact_envelope(frozen.DEVELOPMENT, expected_artifact_type=frozen.PUBLICATION_TYPE,
                                         expected_schema_version=frozen.PUBLICATION_VERSION)
    if publication.manifest_digest != frozen.PUBLICATION_DIGEST or publication.manifest["split_manifest_digest"] != frozen.SPLIT_DIGEST:
        raise ValueError("冻结 Development 或 Split 不匹配")
    return publication


M3_FORMAL_ROOT = Path("/data/yuxiao/Untrusted_Network_Simulation/step6_formal")
M3_FORMAL_POPULATIONS = ("parent-order", "seed-range")


def _m3_deployment_models(e1_path, mate_path):
    """只读取正式部署权重与来源清单，不打开校准预测或结果载荷。"""
    from werewolf.observer_dtrs import matrix_planner as matrix

    models = []
    for name, path, pin in (("e1", e1_path, matrix.M3_E1_DIGEST), ("mate", mate_path, matrix.M3_MATE_DIGEST)):
        manifest_path = path / "manifest.json"
        model_path = path / "models.json"
        if any(path.resolve(strict=True) != path for path in (manifest_path, model_path)):
            raise ValueError("部署权重路径与清单不得经由符号链接")
        manifest = json.loads(manifest_path.read_bytes())
        digest = manifest.pop("manifest_digest")
        payload = model_path.read_bytes()
        binding = manifest["file_table"]["models.json"]
        if (sha256_bytes(canonical_json_bytes(manifest)) != digest or digest != pin
                or manifest["capsule_digest"] != matrix.M3_CAPSULE_DIGEST
                or binding != {"byte_size": len(payload), "sha256": sha256_bytes(payload)}
                or (name == "mate" and manifest["e1_manifest_digest"] != matrix.M3_E1_DIGEST)):
            raise ValueError(f"M3 部署头来源不符：{name}")
        saved = json.loads(payload)
        models.append(saved["models"][saved["selected_method"]] if name == "e1" else saved["tom_conditioned"])
    model, mate_head = models
    expected_features = report_state_probability.FEATURES
    if tuple(model["features"]) != expected_features or tuple(mate_head["features"]) != expected_features[:10]:
        raise ValueError("M3 部署头的冻结特征顺序不符")
    return model, mate_head


def _m3_formal_population(scenarios, population):
    """用明确批准的口径选择完整父场景记录并保留原 ordinal。"""
    listed = list(enumerate(scenarios))
    if population == "parent-order":
        selected = listed[:100]
    elif population == "seed-range":
        selected = sorted(((i, row) for i, row in listed if 10000 <= row["seed"] <= 10099),
                          key=lambda pair: pair[1]["seed"])
    else:
        raise ValueError("正式实验必须指定研究者确认的人口口径")
    if len(selected) != 100 or len({row["seed"] for _, row in selected}) != 100:
        raise ValueError("正式实验人口不是 100 个不同父场景")
    return [{**row, "parent_ordinal": i} for i, row in selected]


def _m3_formal_preflight(directory, population):
    """核对正式人口成员元数据、父计划和回环服务，封存启动输入。"""
    import openai
    from scripts import collect_games
    from werewolf.interventions.gameplay import safe_path, write_once

    parent = directory.parent

    def pinned(relative, expected):
        path = safe_path(parent / relative)
        raw = path.read_bytes()
        if sha256_bytes(raw) != expected:
            raise ValueError(f"正式成员元数据摘要不符：{path}")
        return json.loads(raw)

    ancestry = collect_games.historical_scenarios(parent / "werewolf-baseline/formal/scenarios.json")
    scenarios = _m3_formal_population(ancestry["scenarios"], population)
    seeds = {row["seed"] for row in scenarios}
    ids = {f"step6-formal-{arm}-game-{i:06d}-seed-{row['seed']}"
           for i, row in enumerate(scenarios) for arm in ("native", "m3-no3wd", "full-m3")}
    dev = pinned("publications/paper-development-qwen35-9b-1500-v1/manifest.json",
                 "65646a8e3f35bb609c83961073e74480ef03d54f2c633c47f8681449d1f56816")
    release_path = "splits/paper-canonical-qwen35-9b-5800-v1-release-v1"
    split = pinned(f"{release_path}/manifest.json", "cc705d04cff35bd89d789a15abef9891a85e11f3243bb34ede1a22a1787302f9")
    release = pinned(f"{release_path}/split_membership.json", split["file_table"]["split_membership.json"]["sha256"])
    official = pinned("plans/paper-canonical-qwen35-9b-5800-v1.json",
                      "98a5552916a915c314315274a7c34369b5b831e078daafbcf0b96354807746e6")
    overlaps = {}
    for name, rows, count in (("development", dev["development_games"], 1500), ("release", release["ranked_games"], 5800)):
        if len(rows) != count or len({row["game_id"] for row in rows}) != count:
            raise ValueError(f"历史成员元数据人口不符：{name}")
        overlaps[name] = {"count": count, "id_overlap": sorted(ids & {row["game_id"] for row in rows}),
                          "seed_overlap": sorted(seeds & {row["seed"] for row in rows})}
    if (split["test_count"] != 1000 or seeds.intersection(official["ordered_seed_pool"])
            or any(row["id_overlap"] or row["seed_overlap"] for row in overlaps.values())):
        raise ValueError("正式实验与训练、校准或独立测试人口有交集")
    overlaps["independent_test"] = {"count": 1000, "id_overlap": [], "seed_overlap": [],
                                    "basis": "subset of verified Release membership metadata"}
    for name, pool in (("step6_smoke", range(7200010, 7200020)), ("step6_smoke_r1", range(7200020, 7200025))):
        overlaps[name] = {"count": len(pool), "id_overlap": [], "seed_overlap": sorted(seeds.intersection(pool))}
        if overlaps[name]["seed_overlap"]:
            raise ValueError(f"正式实验与冒烟种子有交集：{name}")

    config_hashes = {"runtime": sha256_bytes(collect_games.RUNTIME.read_bytes()),
                     "deployment": sha256_bytes(collect_games.DEPLOYMENT.read_bytes())}
    if config_hashes != {"runtime": "eeec80877bffbcd6237e7edcd13657ef3ae4ecffff5f1232cbd533e07c0b2eae",
                         "deployment": "3803b3b2575b81b13aa17a7278736fb275cd38acd1b7e122e48cfc7c733cec82"}:
        raise ValueError("正式冻结运行配置摘要不符")
    loopback = "http://127.0.0.1:8000"
    probes = {}
    with openai.DefaultHttpx2Client(trust_env=False, follow_redirects=False, timeout=8) as client:
        for path in ("/health", "/version", "/v1/models"):
            response = client.get(loopback + path)
            response.raise_for_status()
            if path == "/version":
                vllm = response.json()["version"]
            if path == "/v1/models":
                models = response.json()["data"]
        for label, thinking in (("default", None), ("off", False), ("on", True)):
            spec = {"model": "qwen35-9b", "add_generation_prompt": True,
                    "messages": [{"role": "system", "content": "只返回 JSON。"},
                                 {"role": "user", "content": "静态 Tokenizer 核验"}]}
            if thinking is not None:
                spec["chat_template_kwargs"] = {"enable_thinking": thinking}
            response = client.post(loopback + "/tokenize", json=spec)
            response.raise_for_status()
            result = response.json()
            probes[label] = sha256_bytes(canonical_json_bytes(result["tokens"]))
    provenance = official["environment_provenance"]
    if (vllm != "0.27.0"
            or [(m["id"], m["max_model_len"], m["root"]) for m in models]
            != [("qwen35-9b", 8192, provenance["model_path"])]
            or probes["default"] != probes["off"] or probes["off"] == probes["on"]
            or probes["off"] != "880fcbbda1dc719614a8496fdde8f3f5e72e2cae6b6f112f3ca5b3b066515843"):
        raise ValueError("vLLM 模型、容量或 thinking 与冻结服务不符")
    attestation = {"population": population, "parent_plan_digest": ancestry["plan_sha256"], "overlaps": overlaps,
                   "sha256": config_hashes, "matched_provenance": provenance,
                   "service": {"api": loopback, "vllm": vllm, "model": "qwen35-9b", "max_model_len": 8192,
                               "thinking": False, "tokenizer_probes": probes},
                   "development_manifest_digest": dev["manifest_digest"], "release_manifest_digest": split["manifest_digest"]}
    for name, record in (("scenarios.json", scenarios), ("preflight.json", attestation)):
        path = directory / name
        if path.exists():
            if safe_path(path).read_bytes() != canonical_json_bytes(record):
                raise ValueError(f"正式运行输入与已封存字节不符：{name}")
        else:
            write_once(path, record)
    return attestation, scenarios


def run_m3_smoke(directory, *, tunnel_port, population=None, resume=False, preflight_only=False):
    """按同一个场景文件配对冒烟，使用既有 Canonical 执行与回放。"""
    from importlib.metadata import version
    import subprocess
    from scripts import collect_games
    from scripts.run_werewolf_baseline import ROLE_COUNTS
    from werewolf.backends import load_named_backends
    from werewolf.canonical_collection.production_runtime import Classic7RuntimeFactory
    from werewolf.interventions.gameplay_server import execute_three_way_games
    from werewolf.observer_dtrs import matrix_planner as matrix
    from werewolf.observer_dtrs.speech_runtime import M3SpeechPolicy

    directory = directory.absolute()
    initial = ROOT / "data/step6_smoke"
    repeat = ROOT / "data/step6_smoke_r1"
    formal = directory == M3_FORMAL_ROOT
    if directory not in (initial, repeat, M3_FORMAL_ROOT) or directory.resolve(strict=True) != directory:
        raise ValueError("M3 仅允许写入授权的实验根目录")
    arms = matrix.M3_ARMS[1:] if directory == repeat else matrix.M3_ARMS
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    baseline = "a953bd616cfab8e93d2f7df3a396ac1f7bc6e662"
    if formal:
        if collect_games.clean_head() != source or subprocess.check_output(
                ["git", "rev-parse", "HEAD^"], cwd=ROOT, text=True).strip() != baseline:
            raise ValueError("M3 正式实验需要干净的统一提交及其冻结父提交")
        if tunnel_port is not None:
            raise ValueError("正式实验仅直连 Ubuntu 本机服务")
    elif source != baseline or resume or population is not None:
        raise ValueError("M3 冒烟源码基线或运行参数不符")
    source_diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    scenarios_path = directory / "scenarios.json"
    if formal:
        attestation, scenarios = _m3_formal_preflight(directory, population)
    else:
        attestation = json.loads((directory / "preflight.json").read_bytes())
        scenarios = json.loads(scenarios_path.read_bytes())
    seeds = tuple(row["seed"] for row in scenarios)
    expected_seeds = range(7200010, 7200020) if directory == initial else range(7200020, 7200025)
    if not formal and (seeds != tuple(expected_seeds)
            or any(Counter(row["roles"]) != ROLE_COUNTS or row["seat_profiles"] != ["local_qwen"] * 7
                   for row in scenarios)
            or any(v["seed_overlap"] or v["id_overlap"] for v in attestation["overlaps"].values())
            or set(attestation["overlaps"]) != {"baseline", "development", "release", "independent_test"}):
        raise ValueError("M3 场景配对或人口隔离证据不符")
    provenance = dict(attestation["matched_provenance"])
    config = collect_games.cli._runtime(collect_games.RUNTIME)
    if (sha256_bytes(collect_games.RUNTIME.read_bytes()) != attestation["sha256"]["runtime"]
            or sha256_bytes(canonical_json_bytes(config)) != provenance["runtime_config_sha256"]
            or sha256_bytes(collect_games.DEPLOYMENT.read_bytes()) != provenance["serve_config_sha256"]
            or provenance["serving_vllm"] != "0.27.0" or provenance["served_model_name"] != "qwen35-9b"):
        raise ValueError("M3 活体证明和冻结本地配置不符")
    provenance.pop("canonical_split_protocol_digest", None)
    if not formal and (tunnel_port is None or not 1024 <= tunnel_port <= 65535):
        raise ValueError("M3 冒烟需要显式本机回环 SSH 转发端口")
    base_url = attestation["service"]["api"] + "/v1" if formal else f"http://127.0.0.1:{tunnel_port}/v1"
    provenance.update(source_diff_sha256=sha256_bytes(source_diff),
                      scenario_sha256=sha256_bytes(scenarios_path.read_bytes()),
                      preflight_sha256=sha256_bytes((directory / "preflight.json").read_bytes()),
                      seed_rule_identity="step6-fixed-paired-scenarios",
                      client_base_url=base_url, client_python=sys.version.split()[0], client_openai=version("openai"))

    if formal:
        project = directory.parent
        heads = project / "archive/legacy-1500/mixed-lineage/dtrs"
        e1, mate = heads / "report-state-epoch35-probability", heads / "report-state-epoch35-teammate"
        capsule, risk = project / "observer-dtrs/final-tom-cpu-epoch35", project / "dtrs/threshold_selection_manifest"
    else:
        e1, mate, capsule = (initial / "assets" / name for name in ("e1", "mate", "capsule"))
        risk = ROOT / "data/threshold_selection_manifest"
    model, mate_head = _m3_deployment_models(e1, mate)
    thresholds = matrix.epoch35_thresholds(risk, expected_digest=matrix.M3_RISK_DIGEST,
                                          e1_digest=matrix.M3_E1_DIGEST, teammate_digest=matrix.M3_MATE_DIGEST,
                                          capsule_digest=matrix.M3_CAPSULE_DIGEST)
    torch.set_num_threads(1)
    predictor = speech_consequences.Epoch35SpeechConsequencePredictor(
        capsule, expected_manifest_digest=matrix.M3_CAPSULE_DIGEST, device="cpu")
    collect_games.live_preflight(base_url, provenance["served_model_name"])
    print(json.dumps({"event": "preflight_passed", "scenarios": len(scenarios), "source_revision": source,
                      "service": attestation["service"], "provenance": provenance,
                      "capsule": predictor.identity}, ensure_ascii=False), flush=True)
    if preflight_only:
        return

    call_limit = int(provenance["configured_call_limit"])
    if formal:
        from scripts.run_werewolf_baseline import WOLF_PROFILE
        profiles = config["agent_config"]["all_candidates"]
        profiles.append({**next(p for p in profiles if p["profile_name"] == "local_qwen"), "profile_name": WOLF_PROFILE})
    transport = {**config, "backends": {"local_qwen": {**config["backends"]["local_qwen"], "base_url": base_url}}}
    runtime = Classic7RuntimeFactory(runtime_config=config,
                                     backends=load_named_backends(transport, env_file=None, max_retries=0),
                                     configured_call_limit=call_limit)
    results = {}
    for arm in arms:
        collection_id = f"{directory.name.replace('_', '-')}-{arm}"
        policy = None if arm == "native" else partial(M3SpeechPolicy, arm=arm, predictor=predictor, model=model,
                                                      mate_head=mate_head, thresholds=thresholds)
        method = {"method": "native" if policy is None else "Arch-M", "arm": arm}
        if policy is not None:
            method.update(candidate_budget=matrix.M3_BUDGET, capsule_digest=matrix.M3_CAPSULE_DIGEST,
                          probability_manifest_digest=matrix.M3_E1_DIGEST, teammate_manifest_digest=matrix.M3_MATE_DIGEST,
                          binary_cut=0.5 if arm == "m3-no3wd" else None,
                          threshold_manifest_digest=matrix.M3_RISK_DIGEST if arm == "full-m3" else None)
        campaign = {"collection_id": collection_id, "call_limit": call_limit, "target_games": len(seeds),
                    "seed_pool_size": len(seeds)}
        bound = {**provenance, "speech_method_sha256": sha256_bytes(canonical_json_bytes(method))}
        fields = collect_games.plan_fields(campaign, source, bound)
        plan = collect_games.construct_collection_plan(ordered_seed_pool=seeds, **fields)
        plan_path = directory / f"{arm}-plan.json"
        existing = resume and plan_path.exists()
        if existing:
            if collect_games.load_plan(plan_path) != plan:
                raise ValueError("续跑需要原人口、源码、运行配置与方法合约")
        else:
            plan = collect_games.publish_plan(plan_path, plan)
        result = execute_three_way_games(plan=plan, destination=directory / arm, policy_factory=policy,
                                        method=method, runtime_factory=runtime, scenarios=scenarios, record_requests=True,
                                        resume=existing, progress=formal)
        results[arm] = (plan, result.ledger_state)
        print(json.dumps({"arm": arm, "plan_digest": plan.plan_digest, "claimed": len(result.ledger_state.claims),
                          "terminal": len(result.ledger_state.terminals),
                          "completed": result.ledger_state.canonical_success_count}), flush=True)
    if formal:
        from scripts.observer_dtrs_gameplay_report import seal_formal_report
        seal_formal_report(directory, scenarios, results, attestation)


def main(argv=None):
    from werewolf.observer_dtrs import matrix_planner as matrix
    from werewolf.observer_dtrs.speech_runtime import (
        CONDITIONED_SPEECH_ARMS, CONDITIONED_SPEECH_METHOD, CognitionConditionedSpeechPolicy,
        ReportEventArm, ThreeWaySpeechPolicy,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    compare = commands.add_parser("compare", help="评价有原始声明的新候选")
    diagnose = commands.add_parser("diagnose", help="只做既有候选依据诊断")
    online = commands.add_parser("online", help="以正式 ToM+3WD 执行固定种子的 Classic7 运行")
    conditioned = commands.add_parser("online-conditioned", help="运行原生计划和社会价值选择的固定认知条件")
    conditioned.add_argument("--arm", choices=CONDITIONED_SPEECH_ARMS, required=True)
    conditioned.add_argument("--seed-namespace", required=True, help="两臂使用同一名称派生相同的有序种子")
    online_matrix = commands.add_parser("online-matrix", help="运行稀疏矩阵发言策略")
    online_matrix.add_argument("--arm", choices=matrix.ARMS, required=True)
    matrix_population = online_matrix.add_mutually_exclusive_group(required=True)
    matrix_population.add_argument("--seed-namespace")
    matrix_population.add_argument("--baseline-plan", type=Path, help="继承历史表 6 的完整有序场景")
    online_matrix.add_argument("--rerun-original", action="store_true", help="仅重运行 Epoch 35 正式实验的 51 个指定场景")
    online_matrix.add_argument("--epoch35", action="store_true")
    online_matrix.add_argument("--probability-digest")
    online_matrix.add_argument("--teammate-digest")
    online_matrix.add_argument("--six-risk-digest")
    online_matrix.add_argument("--stop-file", type=Path, help="文件出现后结案当前局，在下一个种子认领前退出")
    online_matrix.add_argument("--resume", action="store_true", help="旧进程退出后，仅续跑原 Plan 尚未认领的种子")
    m3 = commands.add_parser("online-m3", help="用既有 Canonical 运行获授权的配对 M3 场景")
    m3.add_argument("--output", type=Path, default=ROOT / "data/step6_smoke")
    m3.add_argument("--tunnel-port", type=int)
    m3.add_argument("--population", choices=M3_FORMAL_POPULATIONS)
    m3.add_argument("--resume", action="store_true", help="续跑正式账本尚未认领的局")
    m3.add_argument("--preflight-only", action="store_true")
    matrix_diagnostic = commands.add_parser("diagnose-matrix", help="无 LLM 的固定 PRE 任务空间诊断")
    matrix_diagnostic.add_argument("--candidate-jsonl", type=Path, required=True)
    matrix_diagnostic.add_argument("--probability-artifact", type=Path, default=probability_study.DESTINATION)
    matrix_candidates = commands.add_parser("matrix-candidates", help="封存固定 PRE 的矩阵及等预算候选评价")
    matrix_candidates.add_argument("--candidate-jsonl", type=Path, required=True)
    matrix_candidates.add_argument("--check-cognition", action="store_true", help="只复测原封存的四个 Matrix-3WD Cognition PRE")
    matrix_candidates.add_argument("--single-cognition-case", action="store_true", help="仅复测 001785 的 Mate-I 辅助动作")
    matrix_candidates.add_argument("--prior-cognition-artifact", type=Path,
                                   default=replay.frozen.DATA / "dtrs/speech-matrix-3wd-cognition-feasibility")
    matrix_candidates.add_argument("--capsule", type=Path)
    matrix_candidates.add_argument("--capsule-digest")
    matrix_candidates.add_argument("--probability-artifact", type=Path, default=probability_study.DESTINATION)
    matrix_candidates.add_argument("--mechanism-artifact", type=Path, default=replay.frozen.DATA / "dtrs/speech-matrix-mechanism")
    matrix_candidates.add_argument("--runtime-config", type=Path, default=ROOT / "configs/runtime/local-qwen35-9b.yaml")
    for command in (online_matrix, matrix_diagnostic, matrix_candidates):
        command.add_argument("--teammate-artifact", type=Path, default=replay.frozen.DATA / "dtrs/report-state-teammate")
        command.add_argument("--six-risk-artifact", type=Path, default=replay.frozen.DATA / "dtrs/report-state-six-risk")
    for command in (compare, diagnose):
        command.add_argument("--candidate-jsonl", type=Path, required=True)
        command.add_argument("--runtime-config", type=Path, required=True)
    online.add_argument("--delta", type=action_selection.parse_delta, required=True)
    for command in (compare, online, conditioned, online_matrix):
        command.add_argument("--capsule", type=Path, required=True)
        command.add_argument("--capsule-digest", required=True)
        command.add_argument("--probability-artifact", type=Path, default=probability_study.DESTINATION)
        if command in (compare, online, conditioned):
            command.add_argument("--risk-artifact", type=Path, default=risk_study.DESTINATION)
    for command in (compare, online):
        command.add_argument("--cognitive-artifact", type=Path, default=cognitive_study.DESTINATION)
    for command in (online, conditioned, online_matrix):
        command.add_argument("--campaign", type=Path, required=True, help="使用现有 Classic7 campaign JSON")
        command.add_argument("--storage-profile", type=Path, help="默认使用现有服务器科研数据目录")
    args = parser.parse_args(argv)

    if args.mode == "online-m3":
        options = dict(tunnel_port=args.tunnel_port, population=args.population, resume=args.resume,
                       preflight_only=args.preflight_only)
        if args.output.absolute() == M3_FORMAL_ROOT:
            from werewolf.interventions.gameplay import safe_path
            from werewolf.tom.run_records import lock_run
            with lock_run(safe_path(args.output) / "run.lock"):
                return run_m3_smoke(args.output, **options)
        return run_m3_smoke(args.output, **options)
    if args.mode == "online-matrix" and args.rerun_original and not (args.epoch35 and args.baseline_plan):
        parser.error("--rerun-original requires --epoch35 and --baseline-plan")
    if args.mode == "online-matrix" and args.epoch35:
        from scripts import collect_games

        if args.arm != "3wd" or not all((args.probability_digest, args.teammate_digest, args.six_risk_digest)):
            parser.error("Epoch 35 online migration requires Matrix-3WD and all three calibrated Artifact digests")
        model, source = replay.load_epoch35_probability_model(
            args.probability_artifact, expected_digest=args.probability_digest, capsule_digest=args.capsule_digest)
        head = matrix.epoch35_teammate(args.teammate_artifact, expected_digest=args.teammate_digest,
                                      e1_digest=args.probability_digest, capsule_digest=args.capsule_digest)
        dual, single = matrix.epoch35_thresholds(
            args.six_risk_artifact, expected_digest=args.six_risk_digest, e1_digest=args.probability_digest,
            teammate_digest=args.teammate_digest, capsule_digest=args.capsule_digest)
        torch.set_num_threads(1)
        predictor = speech_consequences.Epoch35SpeechConsequencePredictor(
            args.capsule, expected_manifest_digest=args.capsule_digest)
        method = {"method": matrix.METHOD, "arm": args.arm, "seed_namespace": args.seed_namespace,
                  "probability_source": source, "final_tom": predictor.identity,
                  "teammate_manifest_digest": args.teammate_digest, "six_risk_manifest_digest": args.six_risk_digest,
                  "dual_thresholds": dual.to_record() if hasattr(dual, "to_record") else dual,
                  "single_thresholds": single.to_record() if hasattr(single, "to_record") else single}
        if args.rerun_original:
            method["optimize"] = True
        factory = partial(CognitionConditionedSpeechPolicy, arm=args.arm, matrix_head=head, matrix_thresholds=(dual, single),
                          model=model, rule=None, predictor=predictor, optimize=method.get("optimize", True))
        rerun_options = {"rerun_original": True} if args.rerun_original else {}
        return collect_games.run_campaign(args.campaign, storage_profile=args.storage_profile, online_policy=(factory, method),
                                          seed_namespace=args.seed_namespace, baseline_plan=args.baseline_plan,
                                          stop_file=args.stop_file, resume=args.resume, **rerun_options)
    if args.mode == "online-matrix" and any(
            (args.baseline_plan, args.probability_digest, args.teammate_digest, args.six_risk_digest)):
        parser.error("historical plan and recalibrated Artifact digests require --epoch35")

    if args.mode == "matrix-candidates":
        from scripts import observer_dtrs_matrix_candidates as fixed

        if args.single_cognition_case and not args.check_cognition:
            parser.error("--single-cognition-case 需要 --check-cognition")
        directory = fixed.CANDIDATE_DIRECTORY
        if args.check_cognition:
            directory = fixed.COGNITION_SINGLE_DIRECTORY if args.single_cognition_case else fixed.COGNITION_CHECK_DIRECTORY
        destination = replay.frozen.DATA / "dtrs" / directory
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"已有固定 PRE 矩阵候选产物：{destination}")
        if not args.check_cognition and (args.capsule is None or args.capsule_digest is None):
            parser.error("完整矩阵候选实验需要 --capsule 及 --capsule-digest")
        teammate, head = matrix.frozen_inputs(args.teammate_artifact, args.six_risk_artifact,
                                               e1_digest=probability_study.E1_MANIFEST_DIGEST)
        publication = _frozen_publication()
        plan, _, _, candidate_digest = replay.read_candidate_study(args.candidate_jsonl)
        cohort = fixed.load_cohort(args.mechanism_artifact, plan, candidate_digest, publication, teammate,
                                   args.probability_artifact, probability_study.E1_MANIFEST_DIGEST)
        if args.check_cognition:
            cases = fixed.select_cognition_cases(args.prior_cognition_artifact, cohort, single=args.single_cognition_case)
            print(json.dumps({"scope": "cognition_check_plan", "cases": [
                {"game_id": item[0]["game_id"], "boundary_id": item[0]["boundary_id"],
                 "arm": "3wd", "budget": size, "prior_status": status} for item, size, status in cases
            ]}, ensure_ascii=False), flush=True)
            agent, settings = generation.load_agent(args.runtime_config)
            rows = [{**fixed.evaluate_cognition_case(item, agent=agent), "prior_status": status}
                    for item, _, status in cases]
            first_pass_successes = sum(row["first_pass_ok"] for row in rows)
            successes = sum(row["status"] == "ok" for row in rows)
            summary = {"scope": "cognition_interface_feasibility", "arm": "3wd", "cases": len(rows),
                       "mechanism_manifest_digest": fixed.MECHANISM_DIGEST,
                       "prior_cognition_manifest_digest": fixed.PRIOR_COGNITION_DIGEST,
                       "runtime_config_sha256": settings["runtime_config_sha256"],
                       "budgets": [size for _, size, _ in cases],
                       "context_limit": fixed.QWEN_CONTEXT_LIMIT,
                       "max_output_tokens": fixed.MATRIX_COGNITION_MAX_TOKENS,
                       "first_pass_success_rate": first_pass_successes / len(rows),
                       "success_rate_with_correction": successes / len(rows),
                       "correction_attempts": sum(row["correction_attempted"] for row in rows),
                       "corrected_successes": successes - first_pass_successes,
                       "all_accepted_and_valid": successes == len(rows),
                       "all_within_context": all(row["context_headroom"] is not None and row["context_headroom"] >= 0
                                                 for row in rows)}
            kind = fixed.COGNITION_CHECK_TYPE
            archive = publish_artifact(destination, manifest_fields={
                "artifact_type": kind, "schema_version": kind, "artifact_identity": destination.name, **summary,
            }, files={"results.json": canonical_json_bytes(summary), "records.jsonl": canonical_jsonl_bytes(rows)})
            print(json.dumps({"path": str(destination), "manifest_digest": archive.manifest_digest, **summary}), flush=True)
            return

        components, source = _social_speech_models(args, publication, load_rule=False)
        if source["probability_source"]["probability_manifest_digest"] != probability_study.E1_MANIFEST_DIGEST:
            raise ValueError("固定 PRE 候选评分需要封存 E1 最终部署参数")
        agent, agent_settings = generation.load_agent(args.runtime_config)
        perceiver, parser_settings = replay.load_perceiver(args.runtime_config)
        identity = {**plan["sources"], "candidate_jsonl_sha256": candidate_digest,
                    "mechanism_manifest_digest": fixed.MECHANISM_DIGEST,
                    "cognition_selection": "joint_task_main_action_index",
                    "six_risk_manifest_digest": matrix.RISK_DIGEST, "teammate_manifest_digest": teammate.manifest_digest,
                    "parent_scope": "sealed_fixed_development_outer_fold_predictions",
                    "posterior_score_scope": fixed.POST_ESTIMAND,
                    "free_arm_scope": "fixed_pre_count_and_visible_3wd_directions_matched",
                    "noopt_scope": "within_matrix_3wd_complete_pool_preferred_candidate",
                    "deployment_score": {"e1": source["probability_source"], "final_tom": source["final_tom"],
                                         "e1_parameters_sha256": sha256_bytes(canonical_json_bytes(components["model"])),
                                         "teammate_parameters_sha256": sha256_bytes(canonical_json_bytes(head)),
                                         "teammate_lambda": head["lambda"]},
                    "runtime": {key: agent_settings[key] for key in
                                ("runtime_config_sha256", "profile", "model", "temperature", "max_tokens", "max_retries")},
                    "parser": parser_settings}
        rows = [fixed.evaluate_pre(item, model=components["model"], head=head, agent=agent,
                                   perceiver=perceiver, predictor=components["predictor"]) for item in cohort]
        results = {**identity, **fixed.summarize(rows)}
        kind = "observer_dtrs_speech_matrix_candidates"
        archive = publish_artifact(destination, manifest_fields={
            "artifact_type": kind, "schema_version": kind, "artifact_identity": destination.name, **identity,
            "source_sha256": {str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in (
                Path(__file__).resolve(), Path(fixed.__file__).resolve(), Path(matrix.__file__).resolve(),
                ROOT / "werewolf/agents/gpt_agent.py", ROOT / "werewolf/agents/llm_agent.py",
                ROOT / "werewolf/agents/prompt_template_v0.py", ROOT / "werewolf/observer_dtrs/speech_runtime.py")},
        }, files={"results.json": canonical_json_bytes(results), "records.jsonl": canonical_jsonl_bytes(rows)})
        print(json.dumps({"path": str(destination), "manifest_digest": archive.manifest_digest, "pres": len(rows)}), flush=True)
        return

    if args.mode in ("diagnose-matrix", "online-matrix"):
        teammate, head = matrix.frozen_inputs(args.teammate_artifact, args.six_risk_artifact,
                                               e1_digest=probability_study.E1_MANIFEST_DIGEST)
        publication = _frozen_publication()
        identity = {"teammate_manifest_digest": teammate.manifest_digest, "six_risk_manifest_digest": matrix.RISK_DIGEST,
                    "dual_thresholds": matrix.DUAL_THRESHOLDS, "single_thresholds": matrix.SINGLE_THRESHOLDS}
        if args.mode == "online-matrix":
            from scripts import collect_games

            components, sources = _social_speech_models(args, publication, load_rule=False)
            if sources["probability_source"]["probability_manifest_digest"] != probability_study.E1_MANIFEST_DIGEST:
                raise ValueError("矩阵策略需要封存 E1")
            sources.pop("risk_manifest_digest")
            method = {"method": matrix.METHOD, "arm": args.arm, "seed_namespace": args.seed_namespace,
                      **sources, **identity}
            factory = partial(CognitionConditionedSpeechPolicy, arm=args.arm, matrix_head=head, **components)
            return collect_games.run_campaign(args.campaign, storage_profile=args.storage_profile,
                                              online_policy=(factory, method), seed_namespace=args.seed_namespace,
                                              stop_file=args.stop_file, resume=args.resume)

        from scripts import observer_dtrs_matrix_diagnostic as diagnostic

        destination = replay.frozen.DATA / "dtrs/speech-matrix-mechanism"
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"已有矩阵机制诊断产物：{destination}")
        plan, _, _, candidate_digest = replay.read_candidate_study(args.candidate_jsonl)
        results, rows = diagnostic.evaluate(plan, publication, teammate, args.probability_artifact)
        identity.update(plan["sources"], candidate_jsonl_sha256=candidate_digest,
                        e1_manifest_digest=probability_study.E1_MANIFEST_DIGEST,
                        source_sha256={str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes())
                                       for path in (Path(matrix.__file__).resolve(), Path(diagnostic.__file__).resolve())})
        kind = "observer_dtrs_speech_matrix_mechanism"
        archive = publish_artifact(destination, manifest_fields={
            "artifact_type": kind, "schema_version": kind, "artifact_identity": destination.name, **identity,
        }, files={"results.json": canonical_json_bytes({**identity, **results}),
                  "records.jsonl": canonical_jsonl_bytes(rows)})
        print(json.dumps({"path": str(destination), "manifest_digest": archive.manifest_digest, **results}), flush=True)
        return

    if args.mode == "online":
        from scripts import collect_games

        components, sources = _decision_models(args, _frozen_publication())
        method = {"method": ReportEventArm.THREE_WAY.value, "thresholds": components["rule"].thresholds.to_record(),
                  "delta_exact": str(args.delta), **sources}
        return collect_games.run_campaign(args.campaign, storage_profile=args.storage_profile,
                                          online_policy=(partial(ThreeWaySpeechPolicy, delta=args.delta, **components), method))

    if args.mode == "online-conditioned":
        from scripts import collect_games

        components, sources = _social_speech_models(args, _frozen_publication())
        method = {"method": CONDITIONED_SPEECH_METHOD, "arm": args.arm, "seed_namespace": args.seed_namespace,
                  "thresholds": components["rule"].thresholds.to_record(), **sources}
        factory = partial(CognitionConditionedSpeechPolicy, arm=args.arm, **components)
        return collect_games.run_campaign(args.campaign, storage_profile=args.storage_profile,
                                          online_policy=(factory, method), seed_namespace=args.seed_namespace)

    destination = DESTINATIONS[args.mode]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"已有候选行动评价产物：{destination}")
    plan, candidate_settings, generated, candidate_digest = replay.read_candidate_study(args.candidate_jsonl)
    publication = _frozen_publication()
    inputs = replay.load_candidate_inputs(plan, publication)
    agent, agent_settings = generation.load_agent(args.runtime_config)
    selector, models = _comparison(args, publication) if args.mode == "compare" else (None, {})
    rows = evaluate_records(generated, inputs, agent, compare=selector)
    if selector is not None:
        score_after_selection(rows, inputs)

    sources = {**plan["sources"], "candidate_jsonl_sha256": candidate_digest, **models}
    verification_settings = {key: agent_settings[key] for key in ("runtime_config_sha256", "backend", "model", "temperature",
                                                                  "max_tokens", "max_retries", "chat_template_kwargs")}
    verification_settings.update(prompt_prefix=action_selection.BASIS_VERIFICATION_PROMPT, response_schema="speech_candidate_bases")
    results = {"scope": "fixed_pre_paired_prediction" if selector is not None else "retrospective_basis_diagnostic",
               "sources": sources, "generation_settings": candidate_settings, "basis_verification_settings": verification_settings,
               **summarize(rows, compare=selector is not None)}
    archive = publish_artifact(destination, manifest_fields={
        "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": destination.name,
        "mode": args.mode, **sources,
        "source_sha256": {str(path.relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in (
            Path(__file__).resolve(), Path(action_selection.__file__).resolve(),
            ROOT / "werewolf/observer_dtrs/speech_candidates.py", ROOT / "werewolf/agents/gpt_agent.py")},
    }, files={"results.json": canonical_json_bytes(results), "records.jsonl": canonical_jsonl_bytes(rows)})
    print(json.dumps({"path": str(destination), "manifest_digest": archive.manifest_digest, "pres": len(rows)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
