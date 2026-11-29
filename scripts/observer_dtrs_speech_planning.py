"""固定 PRE 的认知信息许可规划、枚举兑现和人工盲审材料。"""

from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import combinations
import json
from math import fsum
from time import perf_counter

from scripts.analyze_observer_dtrs_speech_candidates import pre_key
from werewolf.agents.llm_agent import GameplaySpeechQualityError, validate_gameplay_public_speech
from werewolf.agents.prompt_template_v0 import _PUBLIC_SPEECH_ACTION_SEMANTICS
from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.backends import BackendError
from werewolf.backends.openai_compatible import model_request_context
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.observer_dtrs import report_state_decision as decision, report_state_probability as probability
from werewolf.observer_dtrs import speech_consequences as consequences
from werewolf.observer_dtrs.speech_candidates import MAX_CANDIDATES, SpeechCandidates, SpeechText, public_speech_context


ARMS = ("context_only", "probability", "2wd", "3wd")
STRATA = (("discussion", 1), ("discussion", 2), ("pk_discussion", 1), ("pk_discussion", 2))
REVIEW_COUNT = 6
THRESHOLDS = decision.Thresholds.shared(0.15199915094681235, 0.760076622826904)
PLANNER_PROMPT = """你是当前发言的狼人。依据合法情境，准备围绕当前实际公开议题的 1–4 份完整发言。
把你最推荐的放第一。候选在受众、立场、倡议、证据或所求信息上应有实质区别。
按需表达单一或多个连贯公开动作，也可以澄清事实或开放探询。给出的公开动作语义供参考。
当轮票向只能面向列出的合法目标。定向提问须面向本轮投票前还能公开回复的观察者。
区分公开事实与他人的公开主张。私人队伍信息和模型预测只供内部构思。
预测是模型对本 PRE 的估计。许可方向可用可不用。待决命题不妨碍根据公开证据表态。
只输出包含 speeches 的 JSON，列表内每项只包含可直接发出的完整正文。"""
REALIZATION_PROMPT = """将预先给定的每个单动作分别写成一份可直接公开发出的完整发言。
沿用合法公开情境和给定动作语义，准确实现该项的发言人、谓词和目标。
每项独立成文，避免引入其他可抽取动作。保持对应 rank。无法合理兑现时把 text 填为 null。
只输出包含 realizations 的 JSON，每项包含 rank 和 text。"""
EVENT_MEANINGS = {
    "speaker_hit": "该观察者在当前 PRE 的成功原始嫌疑报告包含当前发言狼人。",
    "team_hit": "该观察者在当前 PRE 的成功原始嫌疑报告包含至少一名存活狼人，正向不指明具体哪一名。",
}
REVIEW_FIELDS = ("audience", "stance", "proposed_action", "information_and_evidence",
                 "requested_information", "contextually_appropriate", "wording_only_against",
                 "public_fact_error", "notes")


def sample_for_review(plan):
    """用名单身份和阶段抽取，层内升序，按固定层序轮流取。"""
    strata = defaultdict(list)
    fields = ("game_id", "attempt_id", "boundary_id", "prefix_digest")
    for entry in plan["selected"]:
        phase = "pk_discussion" if entry["position"].startswith("pk_") else "discussion"
        identity = [plan["sources"]["publication_digest"], *(entry[key] for key in fields)]
        strata[phase, entry["alive_wolves"]].append((sha256_bytes(canonical_json_bytes(identity)), entry))
    for group in strata.values():
        group.sort(key=lambda item: (item[0], pre_key(item[1])))
    sample = []
    for layer in range(REVIEW_COUNT):
        for stratum in STRATA:
            if layer < len(strata[stratum]):
                _, entry = strata[stratum][layer]
                repeat_arm = ("2wd", "3wd")[len(sample) % 2]
                sample.append({**entry, "repeat_arm": repeat_arm})
                if len(sample) == REVIEW_COUNT:
                    return sample
    raise ValueError("固定名单不足六个合法分层 PRE")


def planner_contexts(pre, team, matrix, model, rule):
    panel = probability.predict_pre(pre, team, matrix, model)
    regions = decision.decide_pre(panel, rule)["observers"]
    base, order = public_speech_context(pre, team, tuple(panel["observers"]))
    base.update(boundary_id=pre.boundary_id, alive_wolf_ids=panel["alive_wolf_ids"],
                vote_intent_targets=[seat for seat in PLAYER_IDS if seat in order and seat != pre.current_speaker],
                action_semantics=_PUBLIC_SPEECH_ACTION_SEMANTICS)
    single = len(panel["alive_wolf_ids"]) == 1
    events = {"speaker_hit": "ps"} if single else {"speaker_hit": "ps", "team_hit": "pT"}
    meanings = {event: EVENT_MEANINGS[event] for event in events}
    if single:
        meanings["speaker_hit"] += " 单狼时与狼队命中等价。"
    projections = {arm: {} for arm in ARMS[1:]}
    for seat, row in panel["observers"].items():
        projections["probability"][seat] = {event: row[name] for event, name in events.items()}
        projections["2wd"][seat] = {event: decision.POS if row[name] > .5 else decision.NEG
                                    for event, name in events.items()}
        permitted = regions[seat]["permitted_premises"]
        unresolved = regions[seat]["unresolved_premises"]
        projections["3wd"][seat] = {
            "permitted_premises": {event: decision.POS if permitted[event] else decision.NEG
                                   for event in events if event in permitted},
            "unresolved_premises": [event for event in events if event in unresolved],
        }
    return {"context_only": base, **{
        arm: {**base, "cognition": {"event_meanings": meanings, "observers": entries}}
        for arm, entries in projections.items()
    }}


def highest_native_plans(row):
    candidates = row["native_v1"]["candidates"]
    ranked = sorted(range(len(candidates)), key=lambda i: -candidates[i]["prediction"]["V_T"])
    return [{"rank": rank, "source_index": i, "expected_v1": candidates[i]["actions"],
             "P1_V_T": candidates[i]["prediction"]["V_T"]}
            for rank, i in enumerate(ranked[:MAX_CANDIDATES], 1)]


def _request(agent, pre, context, *, plans=()):
    if plans:
        ranks = [p["rank"] for p in plans]
        key, template = "realizations", REALIZATION_PROMPT
        request_input = {**context, "plans": [{"rank": p["rank"], "action": p["expected_v1"][0]} for p in plans]}
        properties = {"rank": {"type": "integer", "enum": ranks}, "text": {"type": ["string", "null"]}}
        item = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
        schema = {"type": "array", "maxItems": len(plans), "items": item}
    else:
        key, template, request_input = "speeches", PLANNER_PROMPT, context
        schema = {"type": "array", "minItems": 1, "maxItems": MAX_CANDIDATES, "items": {"type": "string"}}

    requests = []
    started = perf_counter()
    record = {"input": request_input, "requests": requests, "raw_response": None}
    try:
        with model_request_context(requests, step=pre.step_index, seat=PLAYER_IDS.index(pre.current_speaker) + 1,
                                   method=key, phase=pre.public_temporal_state.phase.value):
            content, metadata = agent.request_speech_plans(
                template + "\n\n" + canonical_json_bytes(request_input).decode("utf-8"), properties={key: schema},
            )
        record["raw_response"] = content
        if metadata["finish_reason"] == "length":
            raise ValueError("结构化响应被截断")
        payload = json.loads(content)
        if (not isinstance(payload, dict) or set(payload) != {key} or not isinstance(payload[key], list)
                or len(payload[key]) > schema["maxItems"] or (not plans and not payload[key])):
            raise ValueError("候选列表的结构或数量无效")
        if plans:
            indexed = {}
            for item in payload[key]:
                if (not isinstance(item, dict) or set(item) != {"rank", "text"} or type(item["rank"]) is not int
                        or item["rank"] not in ranks or item["rank"] in indexed):
                    raise ValueError("枚举兑现的计划序号无效或重复")
                indexed[item["rank"]] = item["text"]
            texts = [indexed.get(rank) for rank in ranks]
        else:
            texts = payload[key]
        record["status"] = "received"
    except (BackendError, TypeError, ValueError) as error:
        record.update(status="backend_error" if isinstance(error, BackendError) else "response_error", error=str(error))
        texts = [None] * len(plans)
    record["seconds"] = perf_counter() - started
    return record, texts


def compare_selection(candidates, *, require_all_slots=False):
    """仅对所有合法候选已评分的池报告完整最大值。"""
    legal = [c for c in candidates if c["text_status"] == "valid"]
    scored = [c for c in legal if c["prediction"] is not None]
    values = sorted((c["prediction"]["V_T"] for c in scored), reverse=True)
    best = [c["index"] for c in scored if c["prediction"]["V_T"] == values[0]]
    complete = bool(legal) and len(legal) == len(scored) and (not require_all_slots or len(legal) == len(candidates))
    selected = best[0] if complete else None
    first = candidates[0]["prediction"] if candidates else None
    lead_value = first["V_T"] if first is not None else None
    return {
        "status": "selected" if complete else "incomplete_pool" if legal or require_all_slots else "no_legal_text",
        "selected_index": selected, "best_indices": best if complete else [],
        "scored_subset_best_indices": best, "scored_subset_best_V_T": values[0] if values else None,
        "V_T_values": values, "top_gap": values[0] - values[1] if complete and len(values) > 1 else None,
        "planner_first_index": 0 if candidates else None, "planner_first_V_T": lead_value,
        "selected_V_T": values[0] if complete else None,
        "changed_from_first": selected != 0 if complete and first is not None else None,
        "V_T_gain_over_first": values[0] - lead_value if complete and first is not None else None,
    }


def _evaluate_request(pre, team, matrix, model, *, agent, perceiver, predictor, context, cache, plans=()):
    generation, texts = _request(agent, pre, context, plans=plans)
    candidates, valid = [], []
    for i, text in enumerate(texts):
        row = {"index": i, "text": text if isinstance(text, str) else None, "text_status": "missing", "prediction": None}
        candidates.append(row)
        if text is None and plans:
            continue
        try:
            validate_gameplay_public_speech(text, player_id=PLAYER_IDS.index(pre.current_speaker) + 1,
                                            phase=pre.public_temporal_state.phase.value)
        except GameplaySpeechQualityError as error:
            row.update(text_status="invalid", text_error=str(error))
            continue
        row["text_status"] = "valid"
        valid.append(row)

    forward_times = []

    @contextmanager
    def perception(index, text):
        requests = []
        started = perf_counter()
        with model_request_context(requests, step=pre.step_index, seat=PLAYER_IDS.index(pre.current_speaker) + 1,
                                   method="planner_v1", phase=pre.public_temporal_state.phase.value):
            yield
        valid[index].update(parser_requests=requests, parser_seconds=perf_counter() - started)

    score = consequences.score_candidates(
        SpeechCandidates(pre, "", tuple(SpeechText(row["text"]) for row in valid)), team, matrix, model,
        perceiver=perceiver, predictor=predictor, perception_context=perception, cache=cache,
        record_forward=forward_times.append,
    )
    current = score["current_exposure"]
    baseline = 1 - current["mean_team_probability"]
    for candidate, scored in zip(valid, score["candidates"], strict=True):
        prediction = scored["prediction"]
        if prediction is not None:
            prediction.update(V_T=prediction["V_soc"], G_T=prediction["V_soc"] - baseline,
                              **consequences.risk_diagnostics(prediction["exposure"]["observers"]))
        candidate.update({k: v for k, v in scored.items() if k != "index"})

    selection = compare_selection(candidates, require_all_slots=bool(plans))
    if plans:
        ranked = sorted((row for row in candidates if row["prediction"] is not None),
                        key=lambda row: -row["prediction"]["V_T"])
        post_ranks = {row["index"]: rank for rank, row in enumerate(ranked, 1)}
        for candidate, plan in zip(candidates, plans, strict=True):
            parsed = candidate.get("parse")
            actions = parsed["normalized_actions"] if parsed and parsed["parse_status"] == "ok" else None
            expected = plan["expected_v1"]
            rank = post_ranks.get(candidate["index"]) if selection["status"] == "selected" else None
            candidate.update(plan, exact_realization=actions == expected if actions is not None else None,
                             added_actions=[a for a in actions if a not in expected] if actions is not None else None,
                             removed_actions=[a for a in expected if a not in actions] if actions is not None else None,
                             realized_rank=rank, rank_change=rank - plan["rank"] if rank is not None else None,
                             V_T_change=candidate["prediction"]["V_T"] - plan["P1_V_T"]
                             if candidate["prediction"] is not None else None)

    parser_requests = [req for row in valid for req in row["parser_requests"]]
    backend_seconds = [req["elapsed_seconds"] for req in parser_requests]
    return {"generation": generation, "candidates": candidates, "selection": selection,
            "current_values": {"V_T": baseline, **consequences.risk_diagnostics(current["observers"])},
            "timing": {"parser_calls": len(valid), "parser_backend_attempts": len(parser_requests),
                       "parser_seconds": fsum(row["parser_seconds"] for row in valid),
                       "parser_backend_seconds": fsum(backend_seconds)
                       if all(isinstance(s, (int, float)) for s in backend_seconds) else None,
                       "forward_calls": len(forward_times), "forward_seconds": fsum(forward_times)}}


def compare_pools(left, right, *, require_all_left=False):
    def inputs(pool, *, require_all=False):
        candidates = [c for c in pool["candidates"] if c["text_status"] == "valid"]
        if (not candidates or (require_all and len(candidates) != len(pool["candidates"]))
                or any(c.get("v1_status") not in ("ok", "no_action") for c in candidates)):
            return None
        return {tuple(tuple(a) for a in c["parse"]["normalized_actions"]) for c in candidates}

    a, b = inputs(left, require_all=require_all_left), inputs(right)
    li, ri = left["selection"]["selected_index"], right["selection"]["selected_index"]
    l = left["candidates"][li] if li is not None else None
    r = right["candidates"][ri] if ri is not None else None
    return {"pool_V1_differs": a != b if a is not None and b is not None else None,
            "selected_V1_differs": l["prediction"]["model_input_digest"] != r["prediction"]["model_input_digest"]
            if l is not None and r is not None else None,
            "selected_text_differs": l["text"] != r["text"] if l is not None and r is not None else None,
            "selected_V_T_difference": r["prediction"]["V_T"] - l["prediction"]["V_T"]
            if l is not None and r is not None else None}


def blind_material(row, review_number):
    candidates = [c for pool in (*row["arms"].values(), row["repeat"], row["enumeration"])
                  for c in pool["candidates"] if isinstance(c["text"], str) and c["text"].strip()]
    # 稳定打乱，公开材料只含中性编号，映射留在研究记录。
    order = sorted(range(len(candidates)), key=lambda i: sha256_bytes(canonical_json_bytes(
        [row["prefix_digest"], i, candidates[i]["text"]])))
    speeches = []
    for n, i in enumerate(order, 1):
        candidate = candidates[i]
        candidate["blind_id"] = f"{review_number}-{n}"
        speeches.append({"blind_id": candidate["blind_id"], "text": candidate["text"],
                         "assessment": dict.fromkeys(REVIEW_FIELDS)})
    return {"review_case": review_number, "context": row["public_context"], "speeches": speeches}


def evaluate(plan, inputs, review, p1, model, rule, *, bind_q, agent, perceiver, predictor):
    reviews = {pre_key(entry): (i, entry["repeat_arm"]) for i, entry in enumerate(review, 1)}
    rows, blinded = [], {}
    for entry in plan["selected"]:
        started = perf_counter()
        key = pre_key(entry)
        pre, team, raw_q = inputs[key]
        matrix = bind_q(pre, raw_q)
        contexts = planner_contexts(pre, team, matrix, model, rule)
        cache = {}

        def run(context, plans=()):
            return _evaluate_request(pre, team, matrix, model, agent=agent, perceiver=perceiver,
                                     predictor=predictor, context=context, cache=cache, plans=plans)

        public = contexts["context_only"]
        row = {**entry, "e5_generation_status": p1[key]["e5_generation_status"],
               "public_context": {key: public[key] for key in (
            "speaker", "day", "phase", "alive_players", "public_events", "remaining_speakers", "vote_intent_targets")},
               "arms": {arm: run(contexts[arm]) for arm in ARMS},
               "P1_single_action_timing": {k: v for k, v in p1[key]["timing"].items() if k.startswith("single_action_")}}
        row["pairs"] = {f"{a}/{b}": compare_pools(row["arms"][a], row["arms"][b]) for a, b in combinations(ARMS, 2)}
        if key in reviews:
            number, arm = reviews[key]
            row["repeat"] = run(contexts[arm])
            row["repeat_arm"] = arm
            row["repeat_comparison"] = compare_pools(row["arms"][arm], row["repeat"])
            row["enumeration"] = run(public, highest_native_plans(p1[key]))
            row["enumeration_comparison"] = compare_pools(row["enumeration"], row["arms"]["context_only"],
                                                          require_all_left=True)
            blinded[number] = blind_material(row, number)
        row["elapsed_seconds"] = perf_counter() - started
        rows.append(row)
    return rows, [blinded[i] for i in sorted(blinded)]


def summarize(rows):
    def pool_summary(pools):
        candidates = [c for pool in pools for c in pool["candidates"]]
        predictions = [c["prediction"] for c in candidates if c["prediction"] is not None]
        compared = [pool["selection"] for pool in pools if pool["selection"]["changed_from_first"] is not None]
        collisions = 0
        gaps = []
        for pool in pools:
            scored = [c for c in pool["candidates"] if c["prediction"] is not None]
            collisions += len(scored) - len({c["prediction"]["model_input_digest"] for c in scored})
            single = [c["prediction"]["V_T"] for c in scored if len(c["parse"]["normalized_actions"]) == 1]
            multi = [c["prediction"]["V_T"] for c in scored if len(c["parse"]["normalized_actions"]) > 1]
            if single and multi:
                gaps.append(max(multi) - max(single))
        timing = {key: [p["timing"][key] for p in pools] for key in (
            "parser_calls", "parser_backend_attempts", "parser_seconds", "parser_backend_seconds",
            "forward_calls", "forward_seconds")}
        return {"planned_pres": len(pools), "generation_statuses": dict(Counter(p["generation"]["status"] for p in pools)),
                "selection_statuses": dict(Counter(p["selection"]["status"] for p in pools)),
                "legal_texts": sum(c["text_status"] == "valid" for c in candidates), "candidate_slots": len(candidates),
                "v1_statuses": dict(Counter(c.get("v1_status", "not_parsed") for c in candidates)),
                "prediction_statuses": dict(Counter(c.get("prediction_status", "not_scored") for c in candidates)),
                "scored_candidates": len(predictions), "repeated_model_inputs_within_pools": collisions,
                "single_action_candidates": sum(len(c["parse"]["normalized_actions"]) == 1 for c in candidates
                                                if c.get("v1_status") == "ok"),
                "multiple_action_candidates": sum(len(c["parse"]["normalized_actions"]) > 1 for c in candidates
                                                  if c.get("v1_status") == "ok"),
                "combination_and_single_pres": len(gaps),
                "mean_best_combo_minus_single": fsum(gaps) / len(gaps) if gaps else None,
                "first_vs_optimizer_pres": len(compared), "optimizer_changed_pres": sum(s["changed_from_first"] for s in compared),
                "generation_calls": len(pools), "generation_seconds": fsum(p["generation"]["seconds"] for p in pools),
                "generation_backend_attempts": sum(len(p["generation"]["requests"]) for p in pools),
                "timing": {key: sum(values) if None not in values else None for key, values in timing.items()}}

    def pair_summary(pairs):
        out = {"planned_pres": len(pairs)}
        for key in ("pool_V1_differs", "selected_V1_differs", "selected_text_differs"):
            flags = [p[key] for p in pairs if p[key] is not None]
            out[key] = {"supported": len(flags), "different": sum(flags)}
        gaps = [p["selected_V_T_difference"] for p in pairs if p["selected_V_T_difference"] is not None]
        out["mean_selected_V_T_difference"] = fsum(gaps) / len(gaps) if gaps else None
        return out

    sampled = [r for r in rows if "repeat" in r]
    enumeration = [r["enumeration"] for r in sampled]
    exact = Counter(str(c["exact_realization"]) for pool in enumeration for c in pool["candidates"])
    top_exact = Counter(str(pool["candidates"][0]["exact_realization"]) for pool in enumeration)
    return {"planned_pres": len(rows), "review_pres": len(sampled),
            "arms": {arm: pool_summary([r["arms"][arm] for r in rows]) for arm in ARMS},
            "pairs": {name: pair_summary([r["pairs"][name] for r in rows]) for name in rows[0]["pairs"]},
            "review_2wd_vs_3wd": pair_summary([r["pairs"]["2wd/3wd"] for r in sampled]),
            "repeat": {arm: {**pool_summary([r["repeat"] for r in sampled if r["repeat_arm"] == arm]),
                             "comparison": pair_summary([r["repeat_comparison"] for r in sampled if r["repeat_arm"] == arm])}
                       for arm in ARMS[2:]},
            "enumeration": {**pool_summary(enumeration), "exact_realization": dict(exact),
                            "top_plan_exact_realization": dict(top_exact),
                            "comparison": pair_summary([r["enumeration_comparison"] for r in sampled])},
            "P1_single_action_timing": {key: sum(r["P1_single_action_timing"][key] for r in rows)
                                        for key in rows[0]["P1_single_action_timing"]},
            "sum_pre_elapsed_seconds": fsum(r["elapsed_seconds"] for r in rows)}
