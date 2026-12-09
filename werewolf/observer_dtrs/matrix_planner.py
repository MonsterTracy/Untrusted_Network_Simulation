"""从权威公开 PRE 构造稀疏 3×3 的任务与主动作掩码。"""

from dataclasses import asdict, dataclass
from itertools import chain
import json
from math import fsum
import re
import unicodedata

import numpy as np

from werewolf.agents.prompt_template_v0 import (
    DiscussionAct, project_discussion_content_indices, project_discussion_vote_stances,
)
from werewolf.artifact_io import open_artifact_envelope, read_artifact_file
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.canonical_collection.speech import V1AnnotationStatus
from werewolf.observer_dtrs import report_state_decision as decision, report_state_probability as probability
from werewolf.strategy.counterfactual_tom import derive_public_phase_speaker_order


METHOD = "matrix_social_intervention"
ARMS = ("3wd", "map-2wd")
OBJECTS = ("Self", "Mate", "Team")
FAMILIES = ("I", "R", "V")
CELLS = tuple(f"{obj}-{family}" for obj in OBJECTS for family in FAMILIES)
IDENTITY = frozenset(("point_as_werewolf", "point_as_non_werewolf", "point_as_villager", "point_as_seer", "point_as_witch"))
ABILITY = frozenset(("check_as_non_werewolf", "check_as_werewolf", "save", "poison"))
RELATION = frozenset(("support", "oppose"))

TEAMMATE_TYPE = "observer_dtrs_report_state_teammate"
TEAMMATE_DIGEST = "bcd28a0c94009dc61fc87b5f44cb2638d1ddc47cfb8d849e8122728d50dfbd09"
RISK_TYPE = "observer_dtrs_report_state_six_risk"
RISK_DIGEST = "7d5162c1521784d30e7e39eb7b9767349ecaac0e2811a6b6fd9d67bb4682a2e1"
EPOCH35_HISTORICAL_RISK_DIGEST = "0224779b74a404adf413e3d4f9754f39f5bf03c31f119913e35aa2975e680026"
EPOCH35_HISTORICAL_POINTS = ((.1529267257237033, .850886023813622), (.11817947012877471, .5129796420414998))
M3_RISK_DIGEST = "d3406b2b9b47a4a9111756e88c8e1971f60cf0cdc1b8c4a8b7b3c7cd9bf0e0f1"
M3_ARMS = ("native", "m3-no3wd", "full-m3")
M3_CAPSULE_DIGEST = "103b7d71b8cb9c6ce23e960eac8d338c176f591e24d1bffb2167a22aab628988"
M3_E1_DIGEST = "dc9d777d0ec00aa546152eec6c21a004c2fd5b132148ddaa820238f91891871d"
M3_MATE_DIGEST = "7ab7951ab7f25d869a20b4e6f6152b805197b07c150491a4daeb52fea9ea4c32"
M3_BUDGET = 3
M3_ORIENTATIONS = ("R_ZERO", "R_POS", "R_NEG")
M3_INTERNAL_SYMBOLS = re.compile(r"\b(?:BND|R_(?:POS|NEG|ZERO)|P[1-7]:[SMT])\b", re.IGNORECASE)
DUAL_THRESHOLDS = (0.15195205962823471, 0.8565281574746385)
SINGLE_THRESHOLDS = (0.15199915094681235, 0.760076622826904)
STATES = ((False, False), (False, True), (True, False), (True, True))


def frozen_inputs(teammate_path, risk_path, *, e1_digest):
    """只接受题设指定的封存概率、六向规则和 E1 来源。"""
    def open_pinned(path, kind, digest):
        archive = open_artifact_envelope(path, expected_artifact_type=kind, expected_schema_version=kind)
        if archive.manifest_digest != digest:
            raise ValueError(f"矩阵 Planner 冻结产物身份不符：{kind}")
        return archive

    teammate = open_pinned(teammate_path, TEAMMATE_TYPE, TEAMMATE_DIGEST)
    risk = open_pinned(risk_path, RISK_TYPE, RISK_DIGEST)
    if teammate.manifest["e1_manifest_digest"] != e1_digest or risk.manifest["teammate_manifest_digest"] != TEAMMATE_DIGEST:
        raise ValueError("矩阵 Planner 冻结产物来源不符")
    head = json.loads(read_artifact_file(teammate, "models.json"))["tom_conditioned"]
    decision.RiskPoint(2, *DUAL_THRESHOLDS)
    decision.RiskPoint(1, *SINGLE_THRESHOLDS)
    if head["lambda"] != .0001 or tuple(head["features"]) != probability.FEATURES[:10]:
        raise ValueError("矩阵 Planner 冻结条件头不符")
    return teammate, head


def epoch35_teammate(path, *, expected_digest, e1_digest, capsule_digest):
    archive = open_artifact_envelope(path, expected_artifact_type=TEAMMATE_TYPE, expected_schema_version=TEAMMATE_TYPE)
    if (archive.manifest_digest != expected_digest or archive.manifest["e1_manifest_digest"] != e1_digest
            or archive.manifest["capsule_digest"] != capsule_digest):
        raise ValueError("Epoch 35 条件头与冻结 E1 或 Capsule 来源不符")
    head = json.loads(read_artifact_file(archive, "models.json"))["tom_conditioned"]
    if tuple(head["features"]) != probability.FEATURES[:10]:
        raise ValueError("Epoch 35 条件头特征不符")
    return head


def epoch35_thresholds(path, *, expected_digest, e1_digest, teammate_digest, capsule_digest):
    historical = expected_digest == EPOCH35_HISTORICAL_RISK_DIGEST
    kind = RISK_TYPE if historical else decision.SELECTION_TYPE
    archive = open_artifact_envelope(path, expected_artifact_type=kind, expected_schema_version=kind)
    m = archive.manifest
    if (archive.manifest_digest != expected_digest or m["e1_manifest_digest"] != e1_digest
            or m["teammate_manifest_digest"] != teammate_digest or m["capsule_digest"] != capsule_digest):
        raise ValueError("Epoch 35 风险规则与冻结概率来源不符")
    if historical:
        for count, point in zip((2, 1), EPOCH35_HISTORICAL_POINTS, strict=True):
            decision.RiskPoint(count, *point)
        return EPOCH35_HISTORICAL_POINTS
    if set(m["file_table"]) != {"selection.json"} or m["selection_folds"] != [0, 1, 2, 3]:
        raise ValueError("正式在线加载仅接受 Fold 0–3 选择资产")
    result = json.loads(read_artifact_file(archive, "selection.json"))
    if result["status"] != "SELECTED":
        raise ValueError("正式风险选择没有可部署工作点")
    points = []
    for label, count in (("dual", 2), ("single", 1)):
        item = result[label]["rule"]
        point = decision.RiskPoint(**{key: item[key] for key in
                                     ("wolf_count", "beta", "alpha", "neg_enabled", "pos_enabled")})
        if (point.wolf_count != count or item["alpha_hex"] != float(point.alpha).hex()
                or item["beta_hex"] != (None if point.beta is None else float(point.beta).hex())
                or (not point.neg_enabled
                    and (item["neg_risk"], item["neg_support_games"], item["neg_coverage"]) != (None, 0, 0))):
            raise ValueError("序列化工作点与风险合同不一致")
        points.append(point)
    return tuple(points)


def report_panel(features, base, head):
    """四态细分保留 E1 自身及团队边际。单狼仅保留自身。"""
    if features[0][0].wolf_count == 1:
        return {seat: {**row, "joint": (row["q0"], 0., row["q2"], 0.)} for seat, row in base.items()}
    x = np.asarray([row[:10] for _, row in features])
    r = probability.binary_head_probability(x, head)
    fields = ("q0", "q1", "q2", "ps", "pT")
    joint, pm = probability.split_teammate_probability(np.asarray([tuple(base[ctx.observer_id][f] for f in fields)
                                                                  for ctx, _ in features]), r)
    return {ctx.observer_id: {**base[ctx.observer_id], "joint": tuple(map(float, row)), "pm": float(mate)}
            for (ctx, _), row, mate in zip(features, joint, pm, strict=True)}


def post_diagnostics(features, observers, head):
    panel = report_panel(features, observers, head)
    self_safe = fsum(row["joint"][0] + row["joint"][1] for row in panel.values()) / len(panel)
    mate_safe = (fsum(1 - row["pm"] for row in panel.values()) / len(panel)
                 if features[0][0].wolf_count == 2 else None)
    return {"V_s": self_safe, "V_m": mate_safe, "V_count": None if mate_safe is None else (self_safe + mate_safe) / 2}


def m3_permissions(regions, wolf_count, *, arm):
    """单狼只保留规范化的 Self，导向由当前许可决定。"""
    axes = "SMT" if wolf_count == 2 else "S"
    direct = {f"P{seat.removeprefix('player')}:{axis}": region
              for seat, row in regions.items() for axis, region in zip(axes, row, strict=True)}
    active = tuple(orientation for orientation, region in zip(M3_ORIENTATIONS, (None, decision.POS, decision.NEG))
                   if (region is None and arm == "full-m3") or region in direct.values())
    return active, direct


def m3_response_format(active, *, direct, event_ids, wolf_count):
    """以当前 PRE 的导向、命题与证据约束解码，保留 XGrammar 字段顺序。"""
    if not active or tuple(r for r in M3_ORIENTATIONS if r in active) != tuple(active):
        raise ValueError("M3 活跃导向无效")

    def object_schema(properties):
        return {"type": "object", "properties": properties,
                "additionalProperties": False, "required": list(properties)}

    text = {"type": "string"}
    texts = {"type": "array", "items": text}

    def references(values):
        return ({"type": "array", "items": {"type": "string", "enum": values}}
                if values else {**texts, "maxItems": 0})

    premises = sorted(key for key, region in direct.items() if region in (decision.POS, decision.NEG))
    focus = sorted(key for key, region in direct.items() if region == decision.BND)
    evidence = sorted(event_ids) + ["private:wolf_identity"]
    if wolf_count == 2:
        evidence.append("private:living_mate")
    goal = object_schema({"objective": text, "focus_players": texts, "cognitive_link": text, "planned_approach": text})
    candidate = object_schema({"orientation": {"type": "string", "enum": list(active)},
                               "declared_premises": references(premises), "bnd_focus": references(focus),
                               "strategy_goal": goal, "evidence_refs": references(evidence), "public_speech_text": text})
    root = object_schema({"candidates": {"type": "array", "items": candidate, "minItems": 0, "maxItems": M3_BUDGET}})
    return {"type": "json_schema", "json_schema": {"name": "m3_speech_pool", "strict": True, "schema": root}}


def _m3_matches_schema(value, schema):
    kind = schema["type"]
    if kind == "object":
        return (type(value) is dict and value.keys() == schema["properties"].keys()
                and all(_m3_matches_schema(value[key], item) for key, item in schema["properties"].items()))
    if kind == "array":
        return (type(value) is list and schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value))
                and all(_m3_matches_schema(item, schema["items"]) for item in value))
    return type(value) is str and ("enum" not in schema or value in schema["enum"])


def m3_parse_pool(raw, response_format):
    """响应整体结构无效时按 F2 处理，缺候选槽保留给完整性核算。"""
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("M3 响应出现重复 JSON 键")
        return obj

    response = json.loads(raw, object_pairs_hook=unique_object)
    if not _m3_matches_schema(response, response_format["json_schema"]["schema"]):
        raise ValueError("M3 响应违反冻结结构或活跃导向枚举")
    return response["candidates"]


def m3_candidate_rejections(plan, direct, evidence_ids, wolf_count):
    """在 V1 之前校验显式前提与精确内部记号。"""
    direction, premises, focus, refs = (plan[name] for name in
                                        ("orientation", "declared_premises", "bnd_focus", "evidence_refs"))
    errors = []
    if any(len(set(values)) != len(values) for values in (premises, focus, refs)):
        errors.append("duplicate_references")
    if any(direct.get(key) not in (decision.POS, decision.NEG) for key in premises):
        errors.append("premise_without_direct_determinate_permission")
    if any(direct.get(key) != decision.BND for key in focus):
        errors.append("focus_without_direct_bnd")
    required = {"R_POS": decision.POS, "R_NEG": decision.NEG}.get(direction)
    if required and all(direct.get(key) != required for key in premises):
        errors.append("required_orientation_premise_absent")
    if direction == "R_ZERO" and not focus:
        if premises:
            errors.append("r_zero_public_uses_premise")
        if decision.BND in direct.values():
            errors.append("r_zero_bnd_focus_required")
    private_refs = {"private:wolf_identity"}
    if wolf_count == 2:
        private_refs.add("private:living_mate")
    if any(ref not in private_refs and ref not in evidence_ids for ref in refs):
        errors.append("evidence_ref_not_legally_available")
    text = plan["public_speech_text"]
    if not text.strip():
        errors.append("empty_or_invalid_speech")
    matches = tuple(match.group() for match in M3_INTERNAL_SYMBOLS.finditer(text))
    if matches:
        errors.append("internal_protocol_symbol")
    return errors, matches


def m3_text_identity(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).encode("utf-8")


def m3_pool_status(candidates, active, has_bnd, *, protocol_ok):
    """保存六个候选数、五个完整性标记及明确池状态。"""
    generated = [slot for slot in candidates if "text" in slot]
    admitted = [slot for slot in generated if not slot["f1"]]
    scored = [slot for slot in admitted if "count" in slot]
    orientations = {slot["plan"]["orientation"] for slot in admitted}
    flags = {
        "budget_complete": len(generated) == len(admitted) == M3_BUDGET,
        "orientation_coverage_complete": orientations == set(active),
        "bnd_focus_complete": not has_bnd or any(slot["plan"]["orientation"] == "R_ZERO" and slot["plan"]["bnd_focus"]
                                                  for slot in admitted),
        "premise_contract_valid": bool(admitted),
        "scoring_complete": bool(admitted) and len(scored) == len(admitted),
    }
    if not protocol_ok or not flags["scoring_complete"]:
        state = "method_failed"
    else:
        state = "complete_contract_pool" if all(flags.values()) else "partial_contract_pool"
    return {"pool_state": state, "flags": flags, "counts": {
        "K_nominal": M3_BUDGET, "K_generated": len(generated), "K_valid": len(admitted), "K_scored": len(scored),
        "K_unique_text": len({m3_text_identity(slot["text"]) for slot in admitted}),
        "K_distinct_input": len({slot["social_prediction"]["model_input_digest"] for slot in scored}),
    }}


def permissions(panel, *, double, arm, thresholds=None):
    """MAP 直接由四态 argmax 得到，不消费三支区域或许可。"""
    if arm not in ARMS:
        raise ValueError("未知矩阵实验臂")
    dual, single = thresholds if thresholds is not None else (DUAL_THRESHOLDS, SINGLE_THRESHOLDS)
    point = dual if double else single
    if arm == "3wd" and not isinstance(point, decision.RiskPoint):
        point = decision.RiskPoint(2 if double else 1, *point)
    objects = OBJECTS if double else OBJECTS[:1]
    permitted = set()
    for seat, row in panel.items():
        if arm == "map-2wd":
            if double:
                state = max(range(len(STATES)), key=row["joint"].__getitem__)
                self_hit, mate_hit = STATES[state]
                positive = (self_hit, mate_hit, self_hit or mate_hit)
            else:
                positive = (row["ps"] > .5,)
            directions = ("POS" if hit else "NEG" for hit in positive)
        else:
            margins = (row["ps"], row["pm"], row["pT"]) if double else (row["ps"],)
            directions = (point.region(p) for p in margins)
        permitted.update((seat, obj, direction) for obj, direction in zip(objects, directions, strict=True)
                         if direction in (decision.NEG, decision.POS))
    return frozenset(permitted)


@dataclass(frozen=True)
class MatrixTask:
    object: str
    family: str
    public_basis: tuple
    required_premise: tuple | None
    main_action_indices: tuple[int, ...]

    @property
    def cell(self):
        return f"{self.object}-{self.family}"


@dataclass(frozen=True)
class PublicIssue:
    speaker: str
    predicate: str
    target: str
    basis: tuple


def _response(issue, prior_claims, *, direct, mate):
    """同一个公开谓词提供直接回应或替代议题的原生语义。"""
    predicate, target = issue.predicate, issue.target
    if predicate in ABILITY:
        result = [("point_as_non_werewolf", target)] if direct and predicate == "check_as_werewolf" else []
        if (predicate, target) in prior_claims:
            result.append((predicate, target))
        return result
    if not direct:
        return [(predicate, target)]
    if predicate == "point_as_werewolf":
        return [("point_as_non_werewolf", target)]
    if predicate == "oppose":
        return [("support", target), ("oppose", issue.speaker)] + ([("oppose", target)] if mate else [])
    return [(predicate, target)]


def _public_issues(pre):
    state = pre.public_temporal_state
    annotations = {a.event_id: a.actions for a in pre.v1_annotations if a.status is V1AnnotationStatus.OK}
    issues = {family: {} for family in FAMILIES}
    prior_claims = {}
    for event in pre.public_event_history.events:
        if event.event_type != "public_speech":
            continue
        for position, act in enumerate(annotations.get(event.event_id, ())):
            if act.subject == pre.current_speaker and act.action in ABILITY:
                prior_claims[act.action, act.object] = (event.event_id, "action", position)
            if event.temporal_state.day != state.day:
                continue
            if act.action in IDENTITY | ABILITY:
                family = "I"
            elif act.action in RELATION:
                family = "R"
            elif act.action == "vote_intent" and event.temporal_state == state:
                family = "V"
            else:
                continue
            issue = PublicIssue(act.subject, act.action, act.object, (event.event_id, "action", position))
            issues[family].setdefault(event.event_id, []).append(issue)
    return issues, prior_claims


def build_tasks(pre, alive_wolves, observers, snapshot):
    """先构造共同任务底表，再由调用方按认知许可激活。"""
    actor = pre.current_speaker
    double = len(alive_wolves) == 2
    groups = {"Self": {actor}}
    if double:
        groups.update(Mate=set(alive_wolves) - {actor}, Team=set(alive_wolves))
    alive = set(pre.alive_observer_ids)
    observers = frozenset(observers)
    order = derive_public_phase_speaker_order(pre)
    events = pre.public_event_history.events
    phase_start = max(i for i, e in enumerate(events) if e.event_type == "phase_change")
    agenda = (events[phase_start].event_id, "agenda", None)
    pk = pre.public_temporal_state.phase.value == "pk_discussion"
    issues, prior_claims = _public_issues(pre)
    ballot = None
    if pk:
        # 顺序推导已验证紧接的完整普通轮票型与空放逐结果。
        ballot = events[phase_start - 2]
        issues["V"][ballot.event_id] = [
            PublicIssue(v.voter, "vote_intent", v.target, (ballot.event_id, "vote", v.voter))
            for v in ballot.votes if v.target is not None
        ]
    vote_issues = tuple(chain.from_iterable(issues["V"].values()))
    all_stances = project_discussion_vote_stances(snapshot)

    def semantic(act):
        return act.action, None if act.target is None else PLAYER_IDS[act.target - 1]

    content = {semantic(snapshot[i]): i for i in project_discussion_content_indices(snapshot)}
    stances = {semantic(act): i for i, act in enumerate(all_stances) if isinstance(act, DiscussionAct)}
    stances["no_commitment", None] = 0
    legal_votes = tuple(target for action, target in stances if action == "vote_intent")
    discussed_votes = {issue.target for issue in vote_issues}
    agenda_targets = set(order) if pk else discussed_votes
    proposed = set(legal_votes) & agenda_targets
    if not pk and not vote_issues:
        proposed = set(legal_votes)
    tasks = []

    def add(obj, family, refs, actions, premise=None):
        lookup = stances if family == "V" else content
        indices = tuple(sorted({lookup[action] for action in actions if action in lookup}))
        claims = (prior_claims[action] for action in actions if action in lookup and action in prior_claims)
        if indices:
            tasks.append(MatrixTask(obj, family, tuple(dict.fromkeys(chain(refs, claims))), premise, indices))

    def alternative(issue):
        return _response(issue, prior_claims, direct=False, mate=False)

    for obj, protected in groups.items():
        for family in ("I", "R"):
            grouped = tuple(issues[family].values())
            direct = tuple(group for group in grouped if protected <= {issue.target for issue in group})
            for group in direct:
                refs = tuple(issue.basis for issue in group)
                main = [act for issue in group if issue.target in protected
                        for act in _response(issue, prior_claims, direct=True, mate=obj == "Mate")]
                main += [act for issue in group if issue.target in alive - protected for act in alternative(issue)]
                add(obj, family, refs, main)
                source = group[0].speaker
                if source in observers:
                    add(obj, family, refs, main, (source, obj, "POS"))

            if obj == "Self" and family == "I" and order[0] == actor and not direct:
                add(obj, family, (agenda,), [("point_as_non_werewolf", actor), ("point_as_villager", actor)])
            if obj == "Team" and not direct:
                continue
            direct_speakers = {group[0].speaker for group in direct}
            joint_refs = tuple(issue.basis for issue in direct[0] if issue.target in protected) if obj == "Team" else ()
            for issue in chain.from_iterable(grouped):
                if issue.speaker in observers and issue.target in alive - protected:
                    refs = (issue.basis, *joint_refs)
                    actions = alternative(issue)
                    if issue.speaker not in direct_speakers:
                        add(obj, family, refs, actions, (issue.speaker, obj, "POS"))
                    add(obj, family, refs, actions, (issue.speaker, obj, "NEG"))

        direct_votes = tuple(issue for issue in vote_issues if issue.target in protected)
        under_pressure = protected <= (discussed_votes | (set(order) if pk else set()))
        if under_pressure:
            targets = proposed if obj == "Team" else proposed - protected
            actions = [("vote_intent", target) for target in targets]
            refs = (agenda, *(issue.basis for issue in vote_issues))
            add(obj, "V", refs, actions)
            for issue in direct_votes:
                if issue.speaker in observers:
                    add(obj, "V", (*refs, issue.basis), actions, (issue.speaker, obj, "POS"))
        direct_speakers = {issue.speaker for issue in direct_votes}
        for issue in vote_issues:
            if issue.speaker in observers and issue.target not in protected:
                actions = alternative(issue)
                if issue.speaker not in direct_speakers:
                    add(obj, "V", (agenda, issue.basis), actions, (issue.speaker, obj, "POS"))
                add(obj, "V", (agenda, issue.basis), actions, (issue.speaker, obj, "NEG"))

    shared = "Team" if double else "Self"
    add(shared, "V", (agenda, *(issue.basis for issue in vote_issues)),
        [("vote_intent", target) for target in proposed] + [("abstain_intent", None), ("no_commitment", None)])
    return tuple(dict.fromkeys(tasks))


def active_tasks(tasks, allowed):
    return {cell: selected for cell in CELLS if (selected := {
        index: task for index, task in enumerate(tasks)
        if task.cell == cell and (task.required_premise is None or task.required_premise in allowed)})}


def task_records(active):
    return {cell: [{"task_index": index, **asdict(task)} for index, task in tasks.items()] for cell, tasks in active.items()}


def public_basis_records(pre, active):
    """让请求中的公开事件引用可解析为发言动作、票型或议程。"""
    refs = dict.fromkeys(ref for tasks in active.values() for task in tasks.values() for ref in task.public_basis)
    events = {event.event_id: event for event in pre.public_event_history.events}
    annotations = {annotation.event_id: annotation for annotation in pre.v1_annotations}
    evidence = []
    for ref in refs:
        event_id, kind, position = ref
        event = events[event_id]
        record = {"reference": ref, **event.temporal_state.to_record()}
        if kind == "action":
            record["action"] = annotations[event_id].actions[position].to_record()
        elif kind == "vote":
            record["vote"] = next(v.to_record() for v in event.votes if v.voter == position)
        evidence.append(record)
    return evidence


def main_actions(active, snapshot):
    """跨格比较使用统一的原生谓词和目标，票向索引不与内容索引混用。"""
    stances = (DiscussionAct("no_commitment", None), *project_discussion_vote_stances(snapshot)[1:])
    actions = {"I": snapshot, "R": snapshot, "V": stances}
    return {cell: frozenset(actions[task.family][index] for task in tasks.values() for index in task.main_action_indices)
            for cell, tasks in active.items()}
