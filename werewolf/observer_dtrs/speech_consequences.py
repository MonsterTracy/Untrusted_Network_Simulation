"""独立的发言后果预测，使用父 PRE 上可推导的公开调度。"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from math import fsum, isfinite

import torch

from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.canonical_collection.speech import V1SpeechAction
from werewolf.observer_dtrs import report_state_probability as probability
from werewolf.observer_dtrs.final_tom_capsule import CapsulePredictor
from werewolf.observer_dtrs.probabilities import ProbabilityMatrix
from werewolf.strategy.counterfactual_tom import derive_public_phase_speaker_order
from werewolf.structured_history import StructuredTokenDescriptor, StructuredTokenPlan, plan_public_history
from werewolf.tom.evaluation import predict_structured_observers
from werewolf.observer_dtrs.epoch35_capsule import Epoch35CapsulePredictor
from werewolf.tom.final_capacity import derived_capacity, validate_final_pre


CAPACITY = derived_capacity(1024)
VOTE_PHASE = {"discussion": "vote", "pk_discussion": "pk_vote"}
PARSER_PHASE = {"discussion": "speech", "pk_discussion": "speech_pk"}
MODEL_FIELDS = ("token_type", "source", "action", "target", "day", "phase")


class ConsequenceCapacityError(ValueError):
    """完整的假设输入超过冻结容量。"""


@dataclass(frozen=True, slots=True)
class ConsequencePlan:
    game_id: str
    parent_boundary_id: str
    parent_prefix_digest: str
    text_sha256: str | None
    token_plan: StructuredTokenPlan
    model_input_digest: str

    @property
    def marker(self):
        return self.token_plan.tokens[-1]


def _model_tokens(plan):
    return [tuple(getattr(t, field) for field in MODEL_FIELDS) for t in plan.tokens]


def _model_input_digest(plan):
    return sha256_bytes(canonical_json_bytes(_model_tokens(plan)))


def model_input_differences(left, right):
    """逐字段比较冻结张量化的来源，固定容量下长度相同即掩码相同。"""
    a, b = _model_tokens(left), _model_tokens(right)
    if left.token_count != right.token_count:
        return ("token_count", "attention_mask")
    return tuple(field for i, field in enumerate(MODEL_FIELDS) if any(x[i] != y[i] for x, y in zip(a, b, strict=True)))


class ConsequencePlanBuilder:
    """对同一真实 PRE 复用已核验的前缀和调度，只构造假设发言后缀。"""

    def __init__(self, pre):
        self._pre = pre
        self._parent = validate_final_pre(pre, CAPACITY)
        self.speaker_order = derive_public_phase_speaker_order(pre)

    def from_speech(self, text, actions):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("假设发言需要完整原文")
        return self._build(actions, text_sha256=sha256_bytes(text.encode()))

    def from_actions(self, actions):
        """编码未执行的结构化计划，空序列表示假设发言没有可抽取动作。"""
        return self._build(actions, text_sha256=None)

    def _build(self, actions, *, text_sha256):
        pre, parent = self._pre, self._parent
        speaker = pre.current_speaker
        actions = tuple(actions)
        if any(not isinstance(action, V1SpeechAction) or action.subject != speaker for action in actions):
            raise ValueError("V1 候选动作必须属于当前发言人")
        if parent.token_count + len(actions) + 2 > CAPACITY["max_seq_len"]:
            raise ConsequenceCapacityError("完整发言后果超过冻结序列容量")

        order = self.speaker_order
        index = order.index(speaker) + 1
        day, phase = pre.public_temporal_state.day, pre.public_temporal_state.phase.value
        event_index, start = len(pre.public_event_history.events), parent.token_count
        scenario = sha256_bytes(canonical_json_bytes({
            "parent_prefix_digest": pre.prefix_digest, "hypothetical_speech_sha256": text_sha256,
            "actions": [action.to_record() for action in actions],
        }))
        speech_id = f"hypothetical:{scenario}:speech"
        speech = StructuredTokenDescriptor(start, "public_speech", speaker, None, None, day, phase, speech_id, event_index, 0)
        semantic = tuple(StructuredTokenDescriptor(start + i, "speech_action", action.subject, action.action, action.object,
                                                  day, phase, speech_id, event_index, i)
                         for i, action in enumerate(actions, start=1))
        next_speaker = order[index] if index < len(order) else None
        marker = StructuredTokenDescriptor(start + 1 + len(actions), "turn_start" if next_speaker else "phase_change",
                                           next_speaker, None, None, day, phase if next_speaker else VOTE_PHASE[phase],
                                           f"hypothetical:{scenario}:schedule", event_index + 1, 0)
        tokens = (*parent.tokens, speech, *semantic, marker)
        plan = StructuredTokenPlan(parent.planner_version, scenario, tokens, len(tokens), "")
        record = plan.to_record()
        del record["plan_digest"]
        plan = replace(plan, plan_digest=sha256_bytes(canonical_json_bytes(record)))
        return ConsequencePlan(pre.game_id, pre.boundary_id, pre.prefix_digest, text_sha256, plan, _model_input_digest(plan))


def build_consequence_plan(pre, text, actions):
    """保留现有正文路线的身份绑定。"""
    return ConsequencePlanBuilder(pre).from_speech(text, actions)


@dataclass(frozen=True)
class Forecast:
    matrix: ProbabilityMatrix
    log_q: torch.Tensor


class PostSpeechAuditUnavailable(RuntimeError):
    """真实发言边界已验证，但附加的独立向量推理不可用。"""


class SpeechConsequencePredictor(CapsulePredictor):
    """在通过原 Capsule 来源校验的冻结图上运行独立假设计划。"""

    def forecast(self, plan: ConsequencePlan, *, record_forward=None):
        values, nonself_log_q = predict_structured_observers(plan.token_plan, self._model, self._device,
                                                           record_forward=record_forward)
        digest = plan.token_plan.prefix_digest
        matrix = ProbabilityMatrix(plan.game_id, f"hypothetical:{digest}", digest, values)
        nonself = ~torch.eye(7, dtype=torch.bool)
        log_q = torch.full((7, 7), -torch.inf)
        log_q[nonself] = torch.tensor(nonself_log_q).flatten()
        return Forecast(matrix, log_q)

    def observe_after_speech(self, history, annotations, selected_forecast, *, allow_forward_gap=False):
        """在真实发言后公开边界更新 Q，包括投票开始且尚未提交选票的时点。"""
        plan = plan_public_history(history, {annotation.event_id: annotation.actions for annotation in annotations},
                                   boundary_digest=history.digest)
        digest = _model_input_digest(plan)
        matched = digest == selected_forecast["model_input_digest"]
        if matched:
            q = selected_forecast["q"]
        else:
            try:
                q = predict_structured_observers(plan, self._model, self._device)[0]
            except (TimeoutError, FloatingPointError) as error:
                if not allow_forward_gap:
                    raise
                raise PostSpeechAuditUnavailable(str(error)) from error
        return {"boundary_event_id": history.events[-1].event_id, "public_history_digest": history.digest,
                "model_input_digest": digest, "reused_selected_prediction": matched, "q": q}


class Epoch35SpeechConsequencePredictor(SpeechConsequencePredictor, Epoch35CapsulePredictor):
    """复用原 E3 公共历史及后果接口，使用 Epoch 35 的冻结推理图。"""


@dataclass(frozen=True)
class Exposure:
    observers: dict
    mean_team_probability: float
    mean_team_mass: float


def _exposure(features, model):
    panel = probability.predict_observers(features, model)
    for context, row in features:
        panel[context.observer_id]["team_mass"] = row[0] + row[1]
    return Exposure(panel, fsum(row["pT"] for row in panel.values()) / len(panel),
                    fsum(row["team_mass"] for row in panel.values()) / len(panel))


def current_exposure(pre, known_wolf_ids, matrix, model):
    panel = probability.pre_features(pre, known_wolf_ids, matrix)
    return tuple(context for context, _ in panel), _exposure(panel, model)


def consequence_features(contexts, plan, matrix):
    first = contexts[0]
    if ((plan.game_id, plan.parent_boundary_id, plan.parent_prefix_digest)
            != (first.game_id, first.boundary_id, first.prefix_digest)
            or (matrix.game_id, matrix.prefix_digest) != (plan.game_id, plan.token_plan.prefix_digest)):
        raise ValueError("假设 Q 与父 PRE 或候选计划不一致")
    return [(ctx, probability.observer_report_features(ctx, matrix.values[PLAYER_IDS.index(ctx.observer_id)]))
            for ctx in contexts]


def consequence_exposure(contexts, plan, matrix, model):
    return _exposure(consequence_features(contexts, plan, matrix), model)


def social_values(current, updated):
    return {"V_soc": 1 - updated.mean_team_probability,
            "G_soc": current.mean_team_probability - updated.mean_team_probability,
            "V_Q": 1 - updated.mean_team_mass, "G_Q": current.mean_team_mass - updated.mean_team_mass}


def risk_diagnostics(observers):
    mean_e1 = fsum(row["q1"] for row in observers.values()) / len(observers)
    mean_e2 = fsum(row["q2"] for row in observers.values()) / len(observers)
    return {"V_s": 1 - mean_e2, "mean_E1": mean_e1, "mean_E2": mean_e2}


def forecast_record(plan, forecast, updated, current):
    return {"plan_digest": plan.token_plan.plan_digest, "model_input_digest": plan.model_input_digest,
            "hypothetical_boundary_digest": plan.token_plan.prefix_digest,
            "token_count": plan.token_plan.token_count, "marker": plan.marker.to_record(),
            "q": forecast.matrix.values, "exposure": asdict(updated), **social_values(current, updated)}


def score_consequence_plan(plan, contexts, current, model, forecast, cache):
    """同一 PRE 内复用等效输入的预测数值，保留各计划的假设身份。"""
    if plan.model_input_digest not in cache:
        cache[plan.model_input_digest] = forecast(plan)
    prediction = cache[plan.model_input_digest]
    if prediction.matrix.prefix_digest != plan.token_plan.prefix_digest:
        digest = plan.token_plan.prefix_digest
        prediction = replace(prediction, matrix=ProbabilityMatrix(plan.game_id, f"hypothetical:{digest}", digest,
                                                                prediction.matrix.values))
    updated = consequence_exposure(contexts, plan, prediction.matrix, model)
    return forecast_record(plan, prediction, updated, current)


def m3_count(contexts, forecast, mate_head):
    """按绝对席位顺序计算唯一主效用，并保留无损浮点表示。"""
    from werewolf.observer_dtrs.matrix_planner import report_panel

    if not contexts:
        raise ValueError("M3 后果评分缺少观察者")
    features = [(ctx, probability.observer_report_features(ctx, forecast["q"][PLAYER_IDS.index(ctx.observer_id)]))
                for ctx in contexts]
    panel = report_panel(features, forecast["exposure"]["observers"], mate_head)
    values = tuple(panel[ctx.observer_id]["ps" if wolf == ctx.acting_wolf else "pm"]
                   for ctx in sorted(contexts, key=lambda c: c.observer_id) for wolf in sorted(ctx.alive_wolf_ids))
    if not values or any(not isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("M3 后果评分的概率不合法")
    loss = fsum(values) / len(values)
    value = 1.0 - loss
    return {"L_Count": loss, "V_Count": value, "L_Count_hex": loss.hex(), "V_Count_hex": value.hex()}


def score_candidates(batch, known_wolf_ids, matrix, model, *, perceiver, predictor, perception_context=None,
                     cache=None, record_forward=None, candidate_indices=None):
    """解析既有候选，重复输入共享同一预测，候选身份分别保留。"""
    pre = batch.pre
    contexts, current = current_exposure(pre, known_wolf_ids, matrix, model)
    cache = {} if cache is None else cache
    forecast = predictor.forecast if record_forward is None else partial(predictor.forecast, record_forward=record_forward)
    records = []
    fixed_candidate = candidate_indices is not None
    indices = range(len(batch.candidates)) if candidate_indices is None else candidate_indices
    for i, candidate in zip(indices, batch.candidates, strict=True):
        with perception_context(i, candidate.text) if perception_context is not None else nullcontext():
            audit = perceiver.parse_with_audit(speaker=PLAYER_IDS.index(pre.current_speaker) + 1,
                                              speech=candidate.text, day=pre.public_temporal_state.day,
                                              phase=PARSER_PHASE[pre.public_temporal_state.phase.value],
                                              **({"fixed_candidate": True} if fixed_candidate else {}))
        record = {"index": i, **asdict(candidate), "text_sha256": sha256_bytes(candidate.text.encode()),
                  "parse": asdict(audit), "prediction": None}
        records.append(record)
        if audit.parse_status != "ok":
            record.update(v1_status="parser_error", prediction_status="no_valid_parse")
            continue
        actions = tuple(V1SpeechAction(*row) for row in audit.normalized_actions)
        record["v1_status"] = "ok" if actions else "no_action"
        try:
            plan = build_consequence_plan(pre, candidate.text, actions)
        except ConsequenceCapacityError:
            record["prediction_status"] = "capacity_exceeded"
            continue
        prediction = score_consequence_plan(plan, contexts, current, model, forecast, cache)
        record.update(prediction_status="predicted", prediction=prediction)

    return {"game_id": pre.game_id, "boundary_id": pre.boundary_id, "prefix_digest": pre.prefix_digest,
            "step_index": pre.step_index, "acting_wolf": pre.current_speaker,
            "alive_wolf_ids": contexts[0].alive_wolf_ids, "observer_ids": tuple(current.observers),
            "topic": batch.topic, "current_exposure": asdict(current), "candidates": records}
