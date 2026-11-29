"""固定 Development PRE 的矩阵候选与等预算对照。"""

from collections import Counter
from dataclasses import asdict
from contextlib import contextmanager
import json
import re
from time import perf_counter
from types import SimpleNamespace

from scripts import analyze_observer_dtrs_speech_candidates as candidates
from scripts import evaluate_observer_dtrs_speech_consequences as replay
from scripts import observer_dtrs_matrix_diagnostic as diagnostic
from werewolf.agents.llm_agent import BeliefValidationError, GameplayGenerationExhausted
from werewolf.artifact_io import canonical_json_bytes, open_artifact_envelope, read_artifact_file
from werewolf.backends import BackendError
from werewolf.backends.openai_compatible import model_request_context
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.observer_dtrs import matrix_planner as matrix, report_state_probability as probability
from werewolf.observer_dtrs.speech_candidates import public_speech_context
from werewolf.observer_dtrs.speech_runtime import SpeechDecisionUnavailable, evaluate_conditioned_pool, matrix_plan_batch


MECHANISM_TYPE = "observer_dtrs_speech_matrix_mechanism"
MECHANISM_DIGEST = "759826112cc4d22f5a3059214d84cf5caa33ba95746ecf6b07e56cdaf41ac349"
ARMS = (*matrix.ARMS, "free-3wd")
POST_ESTIMAND = "fixed_development_pre_deployment_parameter_model_score"
CASE_IDS = ("003080", "005379", "004293", "001784")


def load_cohort(path, plan, candidate_digest, publication, teammate, e1_path, e1_digest):
    """先重建并逐条核对封存机制记录，再允许生成。"""
    archive = open_artifact_envelope(path, expected_artifact_type=MECHANISM_TYPE, expected_schema_version=MECHANISM_TYPE)
    expected = {**plan["sources"], "candidate_jsonl_sha256": candidate_digest, "e1_manifest_digest": e1_digest,
                "teammate_manifest_digest": teammate.manifest_digest, "six_risk_manifest_digest": matrix.RISK_DIGEST}
    if archive.manifest_digest != MECHANISM_DIGEST or any(archive.manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("固定候选实验与封存机制诊断来源不符")
    rows = [json.loads(line) for line in read_artifact_file(archive, "records.jsonl").splitlines()]
    if len(rows) != 30 or len({row["game_id"] for row in rows}) != 30 or len(plan["selected"]) != len(rows):
        raise ValueError("固定候选实验需要封存诊断的 30 个不同游戏 PRE")
    inputs = replay.load_candidate_inputs(plan, publication)
    selected = {candidates.pre_key(row): row for row in plan["selected"]}
    panels = diagnostic.archived_panels(teammate, e1_path, selected, inputs)
    e1_artifact = open_artifact_envelope(e1_path, expected_artifact_type=probability.ARTIFACT_TYPE,
                                       expected_schema_version=probability.ARTIFACT_TYPE)
    e1_outer = json.loads(read_artifact_file(e1_artifact, "results.json"))["outer_selection"]
    mate_results = json.loads(read_artifact_file(teammate, "results.json"))
    cohort = []
    for sealed, entry in zip(rows, plan["selected"], strict=True):
        key = candidates.pre_key(entry)
        pre, team, raw_q = inputs[key]
        panel = panels.get(key, {})
        prepared = diagnostic.prepare(pre, team)
        rebuilt = diagnostic.compare(pre, team, panel, prepared=prepared)
        if rebuilt["status"] != "ok" or canonical_json_bytes({**entry, **rebuilt}) != canonical_json_bytes(sealed):
            raise ValueError(f"无法重现封存机制 PRE：{key}")
        fold = str(entry["fold"])
        base = e1_outer[fold]
        method = base["selected_method"]
        e1_info = {"method": method, "lambda": base["best_lambda"][method], "train_folds": base["selection_folds"]}
        mate_info = None
        if entry["alive_wolves"] == 2:
            mate = mate_results["outer_selection"][fold]
            if mate_results["e1_oof_selections"][fold] != {k: e1_info[k] for k in ("method", "lambda")}:
                raise ValueError(f"队友封存与 E1 折外选择不符：{key}")
            mate_info = {"method": "tom_conditioned", "lambda": mate["best_lambda"]["tom_conditioned"],
                         "train_folds": mate["selection_folds"]}
        for source in (e1_info, mate_info):
            if source is not None and set(map(str, source["train_folds"])) != set(e1_outer) - {fold}:
                raise ValueError(f"折外训练折来源不符：{key}")
        origin = {"scope": "sealed_outer_fold_parent_predictions", "held_fold": entry["fold"],
                  "e1": e1_info, "teammate": mate_info}
        cohort.append((entry, pre, team, candidates.bind_q(pre, raw_q), panel, prepared, rebuilt, origin))
    return cohort


def _native_actor_observation(pre):
    """按 PRE 公共前缀交给原生 Actor 渲染发言目录。"""
    logs = [SimpleNamespace(event="speech_pk" if e.temporal_state.phase.value == "pk_discussion" else "speech",
                            source=PLAYER_IDS.index(e.speaker) + 1,
                            time=f"day {e.temporal_state.day} {e.temporal_state.phase.value}",
                            content={"speech_content": e.raw_text})
            for e in pre.public_event_history.events if e.event_type == "public_speech"]
    state = pre.public_temporal_state
    suffix = "_pk" if state.phase.value == "pk_discussion" else ""
    return {"current_act_idx": PLAYER_IDS.index(pre.current_speaker) + 1, "identity": "Werewolf",
            "day": state.day, "phase": f"{state.day}_day_speech{suffix}", "game_log": logs}


def _free_cognition(active):
    # 只投影矩阵 Cognition 实际收到的原子方向，去掉其任务、依据与格子的对应关系。
    labels = {"Self": "speaker_hit", "Mate": "teammate_hit", "Team": "team_hit"}
    premises = {task.required_premise for tasks in active.values() for task in tasks.values() if task.required_premise}
    return {"candidate_count": len(active), "permitted_predictions": [
        {"observer": seat, "event": labels[obj], "direction": direction} for seat, obj, direction in sorted(premises)
    ]}


def v1_key(actions):
    return tuple(tuple(action) for action in actions)


def _pool_metrics(result, starting_inputs):
    pool = result["candidates"]
    parsed = [c for c in pool if c.get("v1_status") in ("ok", "no_action")]
    plans = Counter(v1_key(c["planned_v1"]) for c in pool)
    actual = Counter(v1_key(c["v1_parse"]["normalized_actions"]) for c in parsed)
    texts = {c["text"] for c in pool if "text" in c}
    digests = Counter(c["social_prediction"]["model_input_digest"] for c in pool if c.get("social_prediction"))
    seen = set(starting_inputs)
    for c in pool:
        if c.get("social_prediction") is not None:
            digest = c["social_prediction"]["model_input_digest"]
            c["input_reused"] = digest in seen
            seen.add(digest)
    vote = {"vote_intent", "abstain_intent"}
    for c in parsed:
        actions = c["v1_parse"]["normalized_actions"]
        c["actual_self_wolf_claim"] = any(u == v and p == "point_as_werewolf" for u, p, v in actions)
        c["vote_stance_differs"] = (v1_key(a for a in c["planned_v1"] if a[1] in vote)
                                    != v1_key(a for a in actions if a[1] in vote))
    return {"legal_plans": len(pool), "distinct_ordered_plans": len(plans),
            "identical_plan_copies": len(pool) - len(plans),
            "identical_plan_pairs": sum(n * (n - 1) // 2 for n in plans.values()),
            "rendered_texts": sum("text" in c for c in pool), "distinct_texts": len(texts),
            "parser_ok": len(parsed), "parser_none": sum(c["v1_status"] == "no_action" for c in parsed),
            "parser_failed": sum(c.get("v1_status") == "parser_error" for c in pool),
            "parser_unresolved": sum("text" in c and "v1_status" not in c for c in pool),
            "plan_matches_v1": sum(c["plan_matches_v1"] for c in parsed),
            "distinct_actual_v1": len(actual), "distinct_model_inputs": len(digests),
            "same_input_collisions": sum(n - 1 for n in digests.values()),
            "reused_inputs": sum(c.get("input_reused", False) for c in pool),
            "actual_self_wolf_claims": sum(c["actual_self_wolf_claim"] for c in parsed),
            "vote_stance_differences": sum(c["vote_stance_differs"] for c in parsed)}


def evaluate_arm(pre, team, q, model, head, *, arm, active, snapshot, public, observation, agent, perceiver, predictor, cache):
    free = arm == "free-3wd"
    result = {"status": "failed", "stage": "plan_generation", "requested_candidates": len(active),
              "candidates": [], "selection": {"status": "incomplete_pool", "selected_index": None},
              "activated": None if free else list(active),
              "active_task_indices": None if free else {cell: list(tasks) for cell, tasks in active.items()},
              "operations": []}
    forwards, initial_inputs = [], set(cache)
    parsed = {}
    parsing_index = None

    @contextmanager
    def request(kind, index):
        calls = []
        start = perf_counter()
        op = {"kind": kind, "candidate_index": index, "requests": calls}
        result["operations"].append(op)
        try:
            with model_request_context(calls, gameplay_only=True, phase=pre.public_temporal_state.phase.value,
                                       step=pre.step_index, seat=observation["current_act_idx"], method=f"{arm}:{kind}"):
                yield
        except Exception as error:
            op["error"] = candidates.error_detail(error)
            raise
        finally:
            op["seconds"] = perf_counter() - start

    @contextmanager
    def perception(index, _):
        nonlocal parsing_index
        parsing_index = index
        with request("parser", index):
            yield

    def capture_parse(**kwargs):
        response = perceiver.parse_with_audit(**kwargs)
        parsed[parsing_index] = asdict(response)
        return response

    def plan():
        if free:
            plans, preferred, claims = agent.plan_free_speech(
                observation, snapshot=snapshot, fixed_public_context=public, cognition=_free_cognition(active))
            return [(p, {}) for p in plans], preferred, claims
        return matrix_plan_batch(agent, observation, None, snapshot, active, matrix.public_basis_records(pre, active),
                                 fixed_public_context=public)

    start = perf_counter()
    try:
        evaluate_conditioned_pool(
            pre, team, q, model, actor=agent, observation=observation, generate=plan, request=request,
            perceiver=SimpleNamespace(parse_with_audit=capture_parse), perception=perception,
            predictor=predictor, audit=result, arm=arm, matrix_head=head, cache=cache, record_forward=forwards.append,
        )
    except (BackendError, BeliefValidationError, GameplayGenerationExhausted, SpeechDecisionUnavailable) as error:
        result["error"] = candidates.error_detail(error)
        last = result["operations"][-1] if result["operations"] else None
        if last and last["kind"] == "parser" and "error" in last:
            result["stage"] = "parser"
            candidate = result["candidates"][last["candidate_index"]]
            candidate.update(v1_status="parser_error", parser_request_error=last["error"])
    else:
        result["status"] = "ok"
        selection = result["selection"]
        selection["V_T_gain_over_preferred"] = selection["selected_V_T"] - selection["preferred_V_T"]
        preferred = result["candidates"][selection["preferred_index"]]
        chosen = result["candidates"][selection["selected_index"]]
        selection.update(changed_text=preferred["text"] != chosen["text"],
                         changed_actual_v1=preferred["v1_parse"]["normalized_actions"] != chosen["v1_parse"]["normalized_actions"],
                         changed_model_input=(preferred["social_prediction"]["model_input_digest"]
                                              != chosen["social_prediction"]["model_input_digest"]))
    # 后一个请求异常中止 E3 时，仍保留较早候选已返回的 Parser 证据。
    for candidate in result["candidates"]:
        if "v1_parse" not in candidate and candidate["index"] in parsed:
            record = parsed[candidate["index"]]
            actions = record["normalized_actions"]
            ok = record["parse_status"] == "ok"
            candidate.update(v1_parse=record, v1_status=("ok" if actions else "no_action") if ok else "parser_error",
                             plan_matches_v1=candidate["planned_v1"] == actions if ok else None)
    result["metrics"] = _pool_metrics(result, initial_inputs)
    result["metrics"]["effective_comparison"] = result["status"] == "ok" and result["metrics"]["distinct_model_inputs"] > 1
    result["timing"] = {"seconds": perf_counter() - start, "forward_calls": len(forwards), "forward_seconds": sum(forwards),
                        "logical_calls": dict(Counter(o["kind"] for o in result["operations"])),
                        "requests": sum(len(o["requests"]) for o in result["operations"]),
                        "retries": sum(max(0, len(o["requests"]) - 1) for o in result["operations"])}
    return result


def _pair(first, second):
    def signatures(pool, read):
        return {read(c) for c in pool["candidates"]}

    def changed(read):
        return read(a) != read(b) if complete else None

    plans = (signatures(first, lambda c: v1_key(c["planned_v1"]))
             != signatures(second, lambda c: v1_key(c["planned_v1"]))
             if first["metrics"]["legal_plans"] and second["metrics"]["legal_plans"] else None)
    complete = first["status"] == second["status"] == "ok"
    if complete:
        a = first["candidates"][first["selection"]["selected_index"]]
        b = second["candidates"][second["selection"]["selected_index"]]
    actual = lambda c: v1_key(c["v1_parse"]["normalized_actions"])
    digest = lambda c: c["social_prediction"]["model_input_digest"]
    fully_parsed = all(pool["metrics"]["parser_ok"] == pool["requested_candidates"] for pool in (first, second))
    return {"plan_pool_differs": plans, "actual_v1_pool_differs": signatures(first, actual) != signatures(second, actual)
            if fully_parsed else None, "model_input_pool_differs": signatures(first, digest) != signatures(second, digest)
            if complete else None, "selected_text_differs": changed(lambda c: c["text"]),
            "selected_index_differs": changed(lambda c: c["index"]),
            "selected_actual_v1_differs": changed(actual), "selected_model_input_differs": changed(digest),
            "selected_V_T_difference": b["social_prediction"]["V_T"] - a["social_prediction"]["V_T"] if complete else None}


def evaluate_pre(item, *, model, head, agent, perceiver, predictor):
    entry, pre, team, q, panel, prepared, mechanism, origin = item
    alive, observers, snapshot, table = prepared
    public, _ = public_speech_context(pre, team, observers)
    observation = _native_actor_observation(pre)
    active = {arm: matrix.active_tasks(table, matrix.permissions(panel, double=len(alive) == 2, arm=arm)) for arm in matrix.ARMS}
    active["free-3wd"] = active["3wd"]
    cache = {}
    arms = {arm: evaluate_arm(pre, team, q, model, head, arm=arm, active=active[arm], snapshot=snapshot,
                              public=public, observation=observation, agent=agent, perceiver=perceiver,
                              predictor=predictor, cache=cache) for arm in ARMS}
    source = arms["3wd"]
    preferred = source["selection"].get("preferred_index")
    noopt = {"source_arm": "3wd", "status": source["selection"]["status"], "selected_index": preferred,
             "V_T": source["selection"].get("preferred_V_T"), "additional_requests": 0}
    return {**entry, "parent_probability": origin, "observers": observers,
            "mechanism": {**mechanism["difference"], "all_bnd": mechanism["all_bnd"]},
            "arms": arms, "noopt": noopt, "paired": {"matrix_map_minus_matrix_3wd": _pair(source, arms["map-2wd"]),
                                                     "free_minus_matrix_3wd": _pair(source, arms["free-3wd"])}}


def _summary(rows):
    arms = {}
    for arm in ARMS:
        pools = [row["arms"][arm] for row in rows]
        selected = [p for p in pools if p["status"] == "ok"]
        arms[arm] = {
            "statuses": dict(Counter(p["status"] for p in pools)),
            "failure_stages": dict(Counter(p["stage"] for p in pools if p["status"] != "ok")),
            "nominal_cognition": len(pools), "nominal_actor": sum(p["requested_candidates"] for p in pools),
            "nominal_parser": sum(p["requested_candidates"] for p in pools),
            "requests": sum(p["timing"]["requests"] for p in pools), "retries": sum(p["timing"]["retries"] for p in pools),
            "actual_cognition_calls": sum(p["timing"]["logical_calls"].get("cognition", 0) for p in pools),
            "actual_actor_calls": sum(p["timing"]["logical_calls"].get("actor", 0) for p in pools),
            "actual_parser_calls": sum(p["timing"]["logical_calls"].get("parser", 0) for p in pools),
            "effective_multi": sum(p["metrics"]["effective_comparison"] for p in pools),
            "changed_index": sum(bool(p["selection"]["changed_from_preferred"]) for p in selected),
            "changed_model_input": sum(p["selection"]["changed_model_input"] for p in selected),
            "mean_V_T_gain_over_preferred": (sum(p["selection"]["V_T_gain_over_preferred"] for p in selected) / len(selected)
                                             if selected else None),
        }
    paired = {}
    for key in ("matrix_map_minus_matrix_3wd", "free_minus_matrix_3wd"):
        counts = {}
        items = [row["paired"][key] for row in rows]
        for field in ("plan_pool_differs", "actual_v1_pool_differs", "model_input_pool_differs", "selected_index_differs", "selected_text_differs",
                      "selected_actual_v1_differs", "selected_model_input_differs", "selected_V_T_difference"):
            values = [item[field] for item in items if item[field] is not None]
            counts[field] = {"paired": len(values), "mean_difference" if field == "selected_V_T_difference" else "different":
                             (sum(values) / len(values) if values else None) if field == "selected_V_T_difference" else sum(values)}
        paired[key] = counts
    budget = sum(report["nominal_cognition"] + report["nominal_actor"] + report["nominal_parser"]
                 for report in arms.values())
    return {"pres": len(rows), "arms": arms, "paired": paired, "nominal_llm_calls": budget,
            "actual_requests": sum(report["requests"] for report in arms.values()),
            "actual_retries": sum(report["retries"] for report in arms.values())}


def summarize(rows):
    groups = {
        "task_difference": [r for r in rows if r["mechanism"]["map_only_task_indices"]],
        "activation_difference": [r for r in rows if r["mechanism"]["map_only_activated"]],
        "any_cell_mask_difference": [r for r in rows if r["mechanism"]["map_only_main_actions_by_cell"]],
        "shared_cell_mask_difference": [r for r in rows if r["mechanism"]["within_cell"]],
        "global_mask_difference": [r for r in rows if r["mechanism"]["map_only_global_main_actions"]],
        "basis_only": [r for r in rows if r["mechanism"]["task_basis_only"]],
        "no_task_difference": [r for r in rows if not r["mechanism"]["map_only_task_indices"]],
        "all_bnd": [r for r in rows if r["mechanism"]["all_bnd"]],
        **{f"{n}_wolf": [r for r in rows if r["alive_wolves"] == n] for n in (1, 2)},
        **{position: [r for r in rows if r["position"] == position] for position in candidates.POSITIONS},
    }
    cases = {case: [r["boundary_id"] for r in rows if re.search(rf"-game-{case}(?:-|$)", r["game_id"])]
             for case in CASE_IDS}
    return {**_summary(rows), "strata": {key: _summary(group) for key, group in groups.items()}, "case_boundaries": cases}


PRIOR_CANDIDATES_DIGEST = "a1b4e29bf54604200f9420ff7157f18b28b518a608ac4b2b0d067bf37f4ce63f"
COGNITION_CHECK_DIRECTORY = "speech-matrix-cognition-feasibility"
CANDIDATE_DIRECTORY = "speech-matrix-candidates-joint-options"


def select_cognition_cases(path, cohort):
    """从前次封存结果固定复测名单，每类状态和每种可获得预算各取首例。"""
    archive = open_artifact_envelope(path, expected_artifact_type="observer_dtrs_speech_matrix_candidates",
                                     expected_schema_version="observer_dtrs_speech_matrix_candidates")
    if archive.manifest_digest != PRIOR_CANDIDATES_DIGEST or archive.manifest.get("mechanism_manifest_digest") != MECHANISM_DIGEST:
        raise ValueError("复测需要原固定 PRE 失败实验的封存结果")
    old = [json.loads(line) for line in read_artifact_file(archive, "records.jsonl").splitlines()]
    pool = []
    for index, (row, item) in enumerate(zip(old, cohort, strict=True)):
        entry = item[0]
        if any(row.get(field) != value for field, value in entry.items()):
            raise ValueError("复测候选 PRE 与原实验不符")
        for arm in matrix.ARMS:
            previous = row["arms"][arm]
            budget = item[6]["arms"][arm]["budget"]
            if previous["requested_candidates"] != budget:
                raise ValueError("复测预算与原实验不符")
            if previous["status"] == "ok":
                group = "success"
            elif (previous["stage"] == "plan_generation" and previous["error"]["type"] == "BeliefValidationError"
                  and previous["error"]["message"].startswith("矩阵主动作不符合已选任务")):
                group = "task_action_mismatch"
            elif previous["stage"] == "plan_generation" and any(
                    call.get("error_type") == "BadRequestError" for op in previous["operations"] for call in op["requests"]):
                group = "bad_request"
            else:
                continue
            pool.append((index, arm, budget, group))

    selected = []
    for wanted in ("bad_request", "task_action_mismatch", "success"):
        match = next((row for row in pool if row[3] == wanted), None)
        if match is None:
            raise ValueError(f"原封存结果缺少复测分层：{wanted}")
        selected.append(match)
    for budget in (1, 2, 3, 6, 7):
        if any(row[2] == budget for row in selected):
            continue
        match = next((row for row in pool if row[2] == budget), None)
        if match is not None:
            selected.append(match)
    return selected


def evaluate_cognition_case(item, arm, *, agent):
    """仅验证一次矩阵 Cognition 请求及合法计划解码。"""
    entry, pre, team, _, panel, prepared, mechanism, _ = item
    alive, observers, snapshot, table = prepared
    public, _ = public_speech_context(pre, team, observers)
    observation = _native_actor_observation(pre)
    active = matrix.active_tasks(table, matrix.permissions(panel, double=len(alive) == 2, arm=arm))
    requests = []
    result = {**entry, "arm": arm, "requested_candidates": mechanism["arms"][arm]["budget"],
              "activated": list(active), "requests": requests}
    start = perf_counter()
    try:
        with model_request_context(requests, gameplay_only=True, phase=pre.public_temporal_state.phase.value,
                                   step=pre.step_index, seat=observation["current_act_idx"], method=f"{arm}:cognition"):
            plans, preferred, _ = matrix_plan_batch(agent, observation, None, snapshot, active,
                                                    matrix.public_basis_records(pre, active), fixed_public_context=public)
    except (BackendError, BeliefValidationError) as error:
        result.update(status="failed", error=candidates.error_detail(error))
    else:
        result.update(status="ok", preferred_index=preferred, legal_plans=len(plans))
    result["seconds"] = perf_counter() - start
    return result
