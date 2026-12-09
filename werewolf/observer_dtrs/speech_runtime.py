"""通过现有 pending PRE 与原生提交执行三支认知及历史研究发言。"""
from dataclasses import asdict, dataclass
from enum import Enum
import json
from math import fsum
import re
from time import perf_counter
from types import SimpleNamespace

from werewolf.strategy.speech_planning import generate_candidates
from werewolf.speech.commit_workflow import commit_public_speech, realize_and_commit
from werewolf.speech.realization import expected_action
from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.canonical_collection.call_audit import AuditedBackend
from werewolf.canonical_collection.public_history import PLAYER_IDS, freeze_public_event_history
from werewolf.canonical_collection.trajectory_evidence import BackendCallPurpose
from werewolf.game_runtime import UNKNOWN, summarize_tom_integration
from werewolf.observer_dtrs.context import contexts_for_pre
from werewolf.observer_dtrs.contextual_policy import contextual_loss, estimate_event
from werewolf.observer_dtrs.decision import LossSpec, Region, TiePolicy, candidate_losses, decide, forced_binary
from werewolf.observer_dtrs.probabilities import ProbabilityMatrix
from werewolf.observer_dtrs.estimation import FittedModel


from werewolf.observer_dtrs.speech_evidence import (
    ObserverCognition, ObserverSelection, SelectionMode, SpeechStrategy,
    process_cognition, select_observer, select_speech, strategy_plan,
)


VERSION = 'observer_dtrs_evidence_speech_research_v3_s1a'


class Comparison(str, Enum):
    STATIC_D3 = 'static_d3'
    CONTEXTUAL_LOSS = 'contextual_loss'
    CONTEXTUAL_SPEECH = 'contextual_loss_and_speech'


@dataclass(frozen=True)
class ResearchPolicy:
    static_loss: LossSpec
    reference_strategy: SpeechStrategy
    contextual_strategy: SpeechStrategy

    def __post_init__(self):
        if (not isinstance(self.static_loss, LossSpec)
                or self.static_loss.tie_policy not in (TiePolicy.TERMINAL_NEG_FIRST, TiePolicy.DEFER_FIRST)
                or self.static_loss not in candidate_losses(tie_policy=self.static_loss.tie_policy)):
            raise ValueError('static comparison requires a registered D3 loss and tie policy')
        if any(not isinstance(s, SpeechStrategy) for s in (self.reference_strategy, self.contextual_strategy)):
            raise TypeError('explicit reference and contextual speech strategies required')

    def to_record(self):
        return {'static_loss': self.static_loss.to_record(),
                'reference_strategy': self.reference_strategy.to_record(),
                'contextual_strategy': self.contextual_strategy.to_record()}


@dataclass(frozen=True)
class SyntheticPrediction:
    """Explicit test-only admission, never an online model provenance proof."""
    matrix: ProbabilityMatrix

    def probabilities(self, pre):
        if not isinstance(self.matrix, ProbabilityMatrix) or (
                self.matrix.game_id, self.matrix.boundary_id, self.matrix.prefix_digest) != (
                pre.game_id, pre.boundary_id, pre.prefix_digest):
            raise ValueError('synthetic prediction PRE mismatch')
        return self.matrix, {'scope': 'SYNTHETIC_TEST_ONLY'}


@dataclass(frozen=True)
class SealedQwen3Source:
    """Adapter for an ORIGINAL admitted predictor; no new loader or source bypass.

    Original source/runtime and full seal verification remain mandatory. Mainline
    cannot impersonate the historical Qwen3 checkout. Never invoked by CPU demo.
    """
    predictor: object
    expected_fit_digest: str
    expected_seal_digest: str

    def probabilities(self, pre):
        if any(not isinstance(s, str) or re.fullmatch('[0-9a-f]{64}', s) is None
               for s in (self.expected_fit_digest, self.expected_seal_digest)):
            raise ValueError('explicit frozen fit/seal SHA-256 pins required')
        from werewolf.tom.qwen3_final import SealedQwen3Predictor, _source_gate, verify_seal
        if type(self.predictor) is not SealedQwen3Predictor:
            raise TypeError('original SealedQwen3Predictor required, not arbitrary Q/provider')
        fit = self.predictor.fit
        if fit.digest != self.expected_fit_digest:
            raise ValueError('frozen fit identity mismatch')
        _source_gate(fit)  # Fail before prediction when current source/runtime differs.
        seal = verify_seal(fit)
        if (seal.manifest_digest != self.expected_seal_digest
                or self.predictor.seal.manifest_digest != seal.manifest_digest):
            raise ValueError('frozen seal identity mismatch')
        values = self.predictor.log_probabilities(pre).exp().tolist()  # Original PRE/capacity/simplex validation.
        matrix = ProbabilityMatrix(pre.game_id, pre.boundary_id, pre.prefix_digest,
                                   tuple(tuple(row) for row in values))
        return matrix, {'scope': 'ORIGINAL_SEALED_QWEN3', 'fit_digest': fit.digest,
                        'seal_digest': seal.manifest_digest,
                        'source': fit.manifest['protocol_inputs']['source']}


def _legal_team(pre, observation):
    actor = PLAYER_IDS.index(pre.current_speaker) + 1
    state = observation.get('authoritative_public_state', {})
    phase = 'speech_pk' if pre.public_temporal_state.phase.value == 'pk_discussion' else 'speech'
    if (observation.get('identity') != 'Werewolf' or observation.get('observer_id') != actor
            or observation.get('current_act_idx') != actor
            or observation.get('phase') != f'{pre.public_temporal_state.day}_day_{phase}'
            or state.get('alive_players') != [PLAYER_IDS.index(p)+1 for p in pre.alive_observer_ids]):
        raise ValueError('current acting wolf legal observation does not bind PRE')
    teams = [log.content.get('wolf_team') for log in observation.get('game_log', [])
             if log.event == 'werewolf_team_info']
    if (len(teams) != 1 or not isinstance(teams[0], list) or len(teams[0]) != 2
            or any(type(n) is not int or n not in range(1, 8) for n in teams[0])
            or len(set(teams[0])) != 2 or actor not in teams[0]):
        raise ValueError('one legally observed two-wolf team required')
    return tuple(PLAYER_IDS[n-1] for n in sorted(teams[0]))


@dataclass(frozen=True)
class SpeechExecution:
    audit: dict  # Private research audit; never forwarded to language or canonical public events.
    step_result: object


def execute_pending_speech(*, env, recorder, actor, source, model, protocol,
                           condition: Comparison, policy: ResearchPolicy,
                           selection_mode: SelectionMode = SelectionMode.EXPLICIT_THREE_WAY):
    """One decision -> original Actor/Parser/verified commit at one pending PRE.

    No role table, supervision reader, runner replacement, retry or fallback. In
    this research adapter the estimator must have controlled-fixture provenance;
    formal OOF-to-online transfer is not admitted by an in-memory model digest.
    """
    if (not isinstance(condition, Comparison) or not isinstance(policy, ResearchPolicy)
            or type(selection_mode) is not SelectionMode):
        raise TypeError('explicit comparison, ResearchPolicy and selection mode required')
    pending = recorder._pending
    if (recorder._env is not env or pending is None or pending.prefix is None
            or pending.handoff is None or pending.raw_action is not None):
        raise ValueError('existing untouched pending speech PRE required')
    pre = pending.prefix
    if freeze_public_event_history(env.public_events).digest != pre.public_event_history.digest:
        raise ValueError('stale pending PRE')
    team = _legal_team(pre, env.get_observation())  # ONLY the current actor's filtered view.
    selection = select_observer(pre, team)
    context = next(c for c in contexts_for_pre(pre, team) if c.observer_id == selection.observer_id)
    if context.wolf_count >= len(context.alive_player_ids) - context.wolf_count:
        raise ValueError('cannot speak after the Classic7 wolf victory condition')
    if type(source) not in (SyntheticPrediction, SealedQwen3Source):
        raise TypeError('validated frozen source or explicit synthetic input required')
    if not isinstance(model, FittedModel):
        raise TypeError('existing D2 FittedModel required')
    if model.record['source']['scope'] != 'controlled_fixture':
        raise ValueError('formal estimator online transfer requires a separately admitted source contract')
    matrix, provenance = source.probabilities(pre)
    loss = policy.static_loss if condition is Comparison.STATIC_D3 else contextual_loss(
        context, tie_policy=policy.static_loss.tie_policy)
    features, estimate, decision = estimate_event(context, matrix, model=model, protocol=protocol, loss=loss)
    strategy = policy.contextual_strategy if condition is Comparison.CONTEXTUAL_SPEECH else policy.reference_strategy
    evidence = process_cognition(pre, panel=(ObserverCognition(
        context, features, model.digest, estimate['level'], loss, decision),))
    chosen = select_speech(pre, evidence, candidates=generate_candidates(pre),
                           strategy=strategy, mode=selection_mode)
    plan, reason = chosen.plan, chosen.reason
    audit = {'version': VERSION, 'condition': condition.value, 'selection': asdict(selection),
             'prediction': {**provenance, 'matrix_digest': sha256_bytes(canonical_json_bytes(asdict(matrix)))},
             'policy': policy.to_record(), 'model_digest': model.digest, 'estimator_level': estimate['level'],
             'features': features.to_record(), 'loss': loss.to_record(), 'decision': decision.to_record(),
             'strategy': strategy.to_record(), 'mapping_reason': reason, 'public_payload': plan.public_payload(),
             'cognitive_processing': evidence.to_record(), 'candidate_selection': chosen.to_record(),
             'game_id': pre.game_id, 'boundary_id': pre.boundary_id, 'prefix_digest': pre.prefix_digest}
    if recorder._pending is not pending or freeze_public_event_history(env.public_events).digest != pre.public_event_history.digest:
        raise ValueError('PRE changed during planning')
    result = realize_and_commit(plan.public_payload(), env=env, actor=actor, recorder=recorder)
    return SpeechExecution(audit, result)


class ReportEventArm(str, Enum):
    TOM_ONLY = 'tom_only'
    TWO_WAY = 'tom_2wd'
    THREE_WAY = 'tom_3wd'


_REPORT_EVENT_OPPORTUNITY = 'ALL_LEGAL_WOLF_SPEECH_PRE'


def _report_event_q_matches(pre, matrix):
    return (type(matrix) is ProbabilityMatrix
            and (matrix.game_id, matrix.boundary_id, matrix.prefix_digest) ==
            (pre.game_id, pre.boundary_id, pre.prefix_digest))


def report_event_probabilities(pre, contexts, matrix, *, m1_parameters):
    from scripts import analyze_observer_dtrs_report_event as study
    from scripts.fit_observer_dtrs_report_event import legal_features

    if not _report_event_q_matches(pre, matrix):
        raise ValueError('Q 与当前 PRE 不一致')
    # 复用固定特征和校准公式，推理行不携带监督标签。
    rows = tuple(SimpleNamespace(sample_id=c.observer_id, features=x)
                 for c, _, x in legal_features(contexts, matrix))
    return study.rebuild_probabilities(rows, 'M1', m1_parameters)


def report_event_directions(probabilities, arm):
    from scripts import analyze_observer_dtrs_report_event as study

    panel = {}
    for seat, probability in probabilities.items():
        if arm is ReportEventArm.THREE_WAY:
            region = decide(probability, study.LOSS).region
            directions = [] if region is Region.BND else [region.value]
        elif arm is ReportEventArm.TWO_WAY:
            region = forced_binary(probability, study.LOSS, tie_policy=study.BINARY_TIE_POLICY)
            directions = [region.value]
        else:
            directions = [Region.POS.value, Region.NEG.value]
        panel[seat] = {'probability': probability, 'adoptable_directions': directions}
    return panel


def report_event_plan_input(pre, team, panel, candidates):
    public_events = pre.public_event_history.to_records()
    context = {
        'speaker': pre.current_speaker, 'alive_players': pre.alive_observer_ids,
        'known_wolf_team': team, 'public_events': public_events,
        'report_predictions': panel,
        'candidates': [plan.public_payload() for plan in candidates],
    }
    basis_refs = (
        'independent', 'keep_both',
        *(f"public:{event['event_id']}" for event in public_events),
        *(f'prediction:{seat}:{direction}' for seat, row in panel.items()
          for direction in row['adoptable_directions']),
    )
    return context, basis_refs


def _report_event_panel(pre, contexts, prediction, *, m1_parameters, arm):
    from scripts import analyze_observer_dtrs_report_event as study

    matrix, provenance = prediction
    probabilities = report_event_probabilities(pre, contexts, matrix, m1_parameters=m1_parameters)
    return {
        'model_digest': study.FIT_DIGEST,
        'loss': study.LOSS.to_record(),
        'prediction': {'source': provenance, 'matrix_digest': sha256_bytes(canonical_json_bytes(matrix.values))},
        'panel': report_event_directions(probabilities, arm),
    }


def _report_event_decision_receipts(calls, actor, context):
    """对齐认知后端请求中的完整输入，保留可确认与未确认的真实调用 ID。"""
    confirmed, unconfirmed = [], []
    if context is None:
        return confirmed, unconfirmed
    expected = canonical_json_bytes(context)
    for call in calls:
        if call.purpose is not BackendCallPurpose.GAMEPLAY_ACTION or call.observer_id != actor:
            continue
        request = call.private_payload.to_value()
        try:
            kwargs = request['kwargs']
            response_format = kwargs.get('response_format') or {}
            if response_format.get('json_schema', {}).get('name') != 'report_event_plan':
                continue
            content = kwargs['messages'][0]['content']
            actual = canonical_json_bytes(json.loads(content.rsplit('\n\n', 1)[-1]))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            unconfirmed.append(call.call_id)
            continue
        if actual == expected:
            receipts = confirmed if request.get('response') is not None else unconfirmed
            receipts.append(call.call_id)
    return confirmed, unconfirmed


class ReportEventGamePolicy:
    """在整局内用同一实验臂处理每个合法狼人发言 PRE。"""

    def __init__(self, *, recorder, agents, predictor, arm, probability, m1_parameters, record_evidence):
        from werewolf.observer_dtrs.final_tom_client import CapsuleGameplayPredictor, REPORT_EVENT_PILOT_SCOPE

        if (type(predictor) is not CapsuleGameplayPredictor or type(arm) is not ReportEventArm
                or len(agents) != len(PLAYER_IDS) or not callable(record_evidence)):
            raise ValueError('整局策略需要固定分臂、研究专用预测器、原 Agent 和证据写入入口')
        predictor.require_report_event_ready()
        self._recorder = recorder
        self._agents = tuple(agents)
        self._predictor = predictor
        self._arm = arm
        self._m1_parameters = m1_parameters
        self._record = record_evidence
        self._q_requests, self._q_successes, self._q_seconds = 0, 0, 0.
        self._tom_integration = []
        self._started = perf_counter()

        self._assignment = {'scope': REPORT_EVENT_PILOT_SCOPE, 'game_id': recorder.game_id,
                            'attempt_id': recorder.claim.attempt_id, 'seed': recorder.claim.seed,
                            'plan_digest': recorder.plan.plan_digest, 'arm': arm.value,
                            'probability': probability, 'opportunity_rule': _REPORT_EVENT_OPPORTUNITY}
        self._assignment['assignment_ref'] = sha256_bytes(canonical_json_bytes(self._assignment))
        self._record('assignment', dict(self._assignment))

    def handle_pre(self, *, env, recorder, call_audit, observation, handoff):
        if recorder is not self._recorder or call_audit is not recorder.call_audit or recorder._env is not env:
            raise ValueError('分配与当前 Canonical Recorder 或环境不匹配')
        if env.phase not in ('speech', 'speech_pk') or observation.get('identity') != 'Werewolf':
            return None

        pre = recorder.public_pre_for_handoff(handoff)
        pending = recorder._pending
        if freeze_public_event_history(env.public_events).digest != pre.public_event_digest:
            raise ValueError('pending PRE 已失效')
        audit = {
            'scope': self._assignment['scope'], 'status': 'ATTEMPTED',
            'arm': self._arm.value, 'assignment_ref': self._assignment['assignment_ref'],
            'game_id': pre.game_id, 'attempt_id': self._assignment['attempt_id'],
            'boundary_id': pre.boundary_id, 'prefix_digest': pre.prefix_digest, 'step_index': pre.step_index,
            'handoff_digest': handoff.handoff_digest, 'acting_wolf': pre.current_speaker,
            'day': pre.public_temporal_state.day, 'phase': pre.public_temporal_state.phase.value,
            'q_requests': 0, 'q_successes': 0, 'q_seconds': 0.,
        }
        before = len(recorder.submitted_gameplay_actions)
        event_index = len(env.public_events)
        legal_prediction = False
        plan_context = None
        try:
            team = _legal_team(pre, observation)
            contexts = contexts_for_pre(pre, team)
            if not contexts:
                raise ValueError('狼人发言 PRE 没有合格的存活非狼观察者')
            candidates = generate_candidates(pre)
            actor = self._agents[observation['current_act_idx'] - 1]
            # 与 Capsule 客户端的 PRE 请求 ID 一致，即使调用未返回也可关联 Owner 日志。
            audit['q_request_id'] = sha256_bytes(canonical_json_bytes({
                'game_id': pre.game_id, 'boundary_id': pre.boundary_id, 'prefix_digest': pre.prefix_digest,
            }))
            started = perf_counter()
            audit['q_requests'] = 1
            try:
                prediction = self._predictor.predict_report_event(pre)
            finally:
                audit['q_seconds'] = perf_counter() - started
            audit['q_successes'] = 1
            matrix, _ = prediction
            legal_prediction = _report_event_q_matches(pre, matrix)
            evidence = _report_event_panel(pre, contexts, prediction,
                                           m1_parameters=self._m1_parameters, arm=self._arm)
            audit.update(evidence)
            plan_context, basis_refs = report_event_plan_input(pre, team, evidence['panel'], candidates)
            with call_audit.action_context(acting_player_id=observation['current_act_idx'],
                    boundary_id=pre.boundary_id, is_public_speech=False):
                index, basis_ref = actor.select_report_event_plan(plan_context, basis_refs=basis_refs)
            payload = candidates[index].public_payload()
            audit.update(candidate_index=index, basis_ref=basis_ref, public_payload=payload)
            if recorder._pending is not pending:
                raise ValueError('发言选择期间 pending PRE 已变化')
            self._record('intent', dict(audit))
            step = realize_and_commit(payload, env=env, actor=actor, recorder=recorder)
            if recorder._pending is not None or len(recorder.submitted_gameplay_actions) != before + 1:
                raise ValueError('原生提交数量或 pending 状态无法确认')
            submitted = recorder.submitted_gameplay_actions[-1]
            annotation = env.speech_annotations[-1]
            event = env.public_events[event_index]
            if ((submitted.boundary_id, submitted.step_index, submitted.actor_id) !=
                    (pre.boundary_id, pre.step_index, pre.current_speaker)
                    or submitted.speaker_pre_belief_handoff != handoff
                    or annotation.event_id not in submitted.resulting_public_event_ids
                    or annotation.event_id != event['event_id']
                    or event['event_type'] != 'public_speech'
                    or submitted.action_payload.to_value() != event['raw_text']
                    or annotation.actions != (expected_action(payload, pre.current_speaker),)):
                raise ValueError('原生提交与该次计划的归属不一致')
        except Exception as error:
            audit['status'] = ('FAILED' if recorder._pending is pending
                               and len(recorder.submitted_gameplay_actions) == before
                               and len(env.public_events) == event_index else 'COMMIT_UNKNOWN')
            audit['error_type'] = type(error).__name__
            self._record_execution(audit, legal_prediction, plan_context)
            raise
        audit['commit'] = {'action_id': submitted.action_id, 'event_id': annotation.event_id,
                           'annotation_digest': annotation.annotation_digest}
        audit['status'] = 'COMMITTED'
        self._record_execution(audit, legal_prediction, plan_context)
        return step

    def _record_execution(self, audit, legal_prediction, plan_context):
        self._q_requests += audit['q_requests']
        self._q_successes += audit['q_successes']
        self._q_seconds += audit['q_seconds']
        calls = tuple(call for call in self._recorder.call_audit.records if call.boundary_id == audit['boundary_id'])
        confirmed, unconfirmed = _report_event_decision_receipts(calls, audit['acting_wolf'], plan_context)
        actor = self._agents[PLAYER_IDS.index(audit['acting_wolf'])]
        backend = getattr(actor, 'backend', None)
        audited = isinstance(backend, AuditedBackend) and backend._audit is self._recorder.call_audit
        if confirmed:
            integrated = 1
        elif plan_context is not None and (unconfirmed or not audited):
            integrated = UNKNOWN
        else:
            integrated = 0
        counts = {'A': audit['q_requests'], 'P': int(legal_prediction), 'S': integrated}
        self._tom_integration.append(counts)
        self._record('execution', {**audit,
                                   'tom_integration': counts,
                                   'decision_call_ids': confirmed,
                                   'unconfirmed_decision_call_ids': unconfirmed,
                                   'plan_calls': sum(c.purpose is BackendCallPurpose.GAMEPLAY_ACTION for c in calls),
                                   'actor_calls': sum(c.purpose is BackendCallPurpose.SPEECH_GENERATION for c in calls),
                                   'parser_calls': sum(c.purpose is BackendCallPurpose.SPEECH_PERCEPTION for c in calls)})

    def after_step(self, *, env, done, info):
        """保留 Canonical 的普通后续策略。"""

    def after_game(self, *, env, winner):
        # 完整游戏胜者由随后进行的原生 Replay 核验。
        summary = self._recorder.call_audit.summary()
        self._record('runtime', {**self._assignment, 'elapsed_seconds': perf_counter() - self._started,
                                 'q_requests': self._q_requests, 'q_successes': self._q_successes,
                                 'q_seconds': self._q_seconds,
                                 'tom_integration': summarize_tom_integration(self._tom_integration),
                                 'backend_calls': summary.used_calls, 'backend_retries': summary.retry_calls})


class SpeechDecisionUnavailable(RuntimeError):
    """当前狼人发言没有可执行的正式选择。"""

    def __init__(self, status, *, method="ToM+3WD"):
        self.status = status
        super().__init__(f"{method} 无法完成发言决策：{status}")


def _commit_scored_speech(selected, *, pre, env, recorder, handoff, predictor, audit):
    audit['stage'] = 'commit'
    step = commit_public_speech(selected['text'], pre=pre, env=env, recorder=recorder, handoff=handoff,
                                scored_candidate=selected)
    annotation = env.speech_annotations[-1]
    audit['commit'] = {'action_id': recorder.submitted_gameplay_actions[-1].action_id,
                       'event_id': annotation.event_id, 'annotation_digest': annotation.annotation_digest}
    audit['stage'] = 'post_speech_final_tom'
    audit['post_speech'] = predictor.observe_after_speech(
        freeze_public_event_history(env.public_events), env.speech_annotations, selected['social_prediction'],
    )
    return step


def evaluate_m3_pool(pre, team, q, model, *, raw, response_format, direct, active, perceiver, predictor, mate_head,
                     perception, audit):
    """先裁定整批 F1，再解析、评分并执行精确同分选择。"""
    from werewolf.observer_dtrs import matrix_planner as matrix
    from werewolf.observer_dtrs.action_selection import m3_select
    from werewolf.observer_dtrs.speech_candidates import SpeechCandidates, SpeechText
    from werewolf.observer_dtrs.speech_consequences import m3_count, score_candidates

    contexts = contexts_for_pre(pre, team)
    wolf_count = contexts[0].wolf_count
    bnd = "BND" in direct.values()
    candidates = [{"index": i, "candidate_id": f"{pre.boundary_id}:{i}", "status": "missing"}
                  for i in range(matrix.M3_BUDGET)]
    audit["candidates"] = candidates
    audit["pool"] = matrix.m3_pool_status(candidates, active, bnd, protocol_ok=False)
    plans = matrix.m3_parse_pool(raw, response_format)
    events = {event.event_id for event in pre.public_event_history.events}
    for slot, plan in zip(candidates, plans):
        text = plan["public_speech_text"]
        errors, matches = matrix.m3_candidate_rejections(plan, direct, events, wolf_count)
        slot.update(plan=plan, text=text, text_sha256=sha256_bytes(text.encode("utf-8")),
                    f1=errors, internal_protocol_matches=matches, status="rejected" if errors else "admitted")
    admitted = [slot for slot in candidates if slot["status"] == "admitted"]
    audit["pool"] = matrix.m3_pool_status(candidates, active, bnd, protocol_ok=True)
    if not admitted:
        raise SpeechDecisionUnavailable("F2:no_admitted_candidates", method="M3")
    audit["stage"] = "v1_and_consequence"
    batch = SpeechCandidates(pre, "", tuple(SpeechText(slot["text"]) for slot in admitted))
    social = score_candidates(batch, team, q, model, perceiver=perceiver, predictor=predictor,
                              perception_context=perception, candidate_indices=tuple(slot["index"] for slot in admitted))
    for slot, scored in zip(admitted, social["candidates"], strict=True):
        if (scored["index"], scored["text_sha256"]) != (slot["index"], slot["text_sha256"]):
            raise SpeechDecisionUnavailable("F2:scoring_identity_mismatch", method="M3")
        slot.update(v1_parse=scored["parse"], v1_status=scored["v1_status"], prediction_status=scored["prediction_status"])
        forecast = scored["prediction"]
        if forecast is not None:
            slot.update(count=m3_count(contexts, forecast, mate_head), social_prediction=forecast, status="scored")
    audit["pool"] = matrix.m3_pool_status(candidates, active, bnd, protocol_ok=True)
    if not audit["pool"]["flags"]["scoring_complete"]:
        raise SpeechDecisionUnavailable("F2:invalid_candidate_consequence", method="M3")
    audit["stage"] = "selection"
    selected, selection = m3_select(pre, admitted)
    audit["selection"] = selection
    return selected


class M3SpeechPolicy:
    """通过同一个 pending PRE 入口执行两个 M3 实验臂。"""

    def __init__(self, *, agents, predictor, model, mate_head, thresholds, arm, record_evidence):
        if arm not in ("m3-no3wd", "full-m3") or (arm == "full-m3" and thresholds is None):
            raise ValueError("M3 需要合法实验臂及其冻结工作点")
        self.arm = arm
        self.agents = tuple(agents)
        self.predictor = predictor
        self.model = model
        self.mate_head = mate_head
        self.thresholds = thresholds
        self.record_evidence = record_evidence

    def handle_pre(self, *, env, recorder, call_audit, observation, handoff):
        if env.phase not in ("speech", "speech_pk") or observation.get("identity") != "Werewolf":
            return None

        from werewolf.agents.prompt_template_v0 import m3_speech_messages
        from werewolf.observer_dtrs import matrix_planner as matrix, report_state_probability as probability
        from werewolf.observer_dtrs.report_state_decision import m3_report_regions
        from werewolf.observer_dtrs.speech_consequences import PostSpeechAuditUnavailable

        if call_audit is not recorder.call_audit or recorder._env is not env:
            raise ValueError("M3 需要当前原生记录器与调用账本")
        pre = recorder.public_pre_for_handoff(handoff)
        audit = {"method": "M3", "arm": self.arm, "game_id": pre.game_id, "boundary_id": pre.boundary_id,
                 "step_index": pre.step_index, "prefix_digest": pre.prefix_digest, "acting_wolf": pre.current_speaker,
                 "stage": "pre", "phase": pre.public_temporal_state.phase.value, "day": pre.public_temporal_state.day,
                 "commit_status": "not_committed", "post_speech_audit_status": "not_attempted"}
        try:
            frozen_identity = canonical_json_bytes(self.predictor.identity)
            team = _legal_team(pre, observation)
            seat = PLAYER_IDS.index(pre.current_speaker) + 1
            if seat != env.current_act_idx + 1 or freeze_public_event_history(env.public_events).digest != pre.public_event_digest:
                raise ValueError("M3 发言者或公开 PRE 已变化")
            audit["stage"] = "current_tom"
            prediction = self.predictor.predict(pre)
            q = ProbabilityMatrix(prediction.game_id, prediction.boundary_id, prediction.prefix_digest, prediction.probabilities)
            features = probability.pre_features(pre, team, q)
            wolves = features[0][0].alive_wolf_ids
            wolf_count = len(wolves)
            point = self.thresholds[2 - wolf_count] if self.arm == "full-m3" else None
            panel = matrix.report_panel(features, probability.predict_observers(features, self.model), self.mate_head)
            regions = m3_report_regions(panel, wolf_count=wolf_count, point=point)
            active, direct = matrix.m3_permissions(regions, wolf_count, arm=self.arm)
            audit.update(wolf_count=wolf_count, alive_wolves=wolves, cognition=regions, active_orientations=active,
                         stage="planning")
            messages = m3_speech_messages(pre, team=team, cognition=regions, active=active,
                                          neg_enabled=point is None or point.neg_enabled)
            response_format = matrix.m3_response_format(
                active, direct=direct, event_ids=(event.event_id for event in pre.public_event_history.events),
                wolf_count=wolf_count)
            with call_audit.action_context(acting_player_id=seat, boundary_id=pre.boundary_id, is_public_speech=True):
                raw, metadata = self.agents[seat - 1].plan_m3_speech(observation, messages=messages,
                                                                   response_format=response_format)
            audit["planning_finish_reason"] = metadata["finish_reason"]
            if metadata["finish_reason"] != "stop":
                raise SpeechDecisionUnavailable("F2:planning_finish", method="M3")

            def perception(index, speech):
                return call_audit.candidate_perception_context(boundary_id=pre.boundary_id, speaker_id=seat,
                                                               candidate_index=index, speech=speech)

            selected = evaluate_m3_pool(pre, team, q, self.model, raw=raw, response_format=response_format, direct=direct,
                                        active=active, perceiver=env.speech_perceiver, predictor=self.predictor,
                                        mate_head=self.mate_head, perception=perception, audit=audit)
            audit["stage"] = "commit"
            step = self._commit(selected, pre=pre, env=env, recorder=recorder, handoff=handoff, audit=audit)
            audit["stage"] = "post_speech_audit"
            history = freeze_public_event_history(env.public_events)
            check_post_identity = (len(env.speech_annotations) > 0
                                   and env.speech_annotations[-1].event_id == audit["commit"]["event_id"]
                                   and history.events[-1].event_id == audit["commit"]["terminal_public_event_id"]
                                   and canonical_json_bytes(self.predictor.identity) == frozen_identity)
            if not check_post_identity:
                raise SpeechDecisionUnavailable("F2:post_commit_state_or_asset_identity", method="M3")
            try:
                observed = self.predictor.observe_after_speech(history, env.speech_annotations,
                                                               selected["social_prediction"], allow_forward_gap=True)
            except PostSpeechAuditUnavailable as error:
                if canonical_json_bytes(self.predictor.identity) != frozen_identity:
                    raise SpeechDecisionUnavailable("F2:post_audit_asset_identity", method="M3") from error
                audit.update(post_speech_audit_status="failed", observed_post_q=None, post_speech_audit_error=str(error))
            else:
                if (observed["public_history_digest"] != history.digest
                        or observed["boundary_event_id"] != history.events[-1].event_id
                        or canonical_json_bytes(self.predictor.identity) != frozen_identity):
                    raise SpeechDecisionUnavailable("F2:post_audit_identity", method="M3")
                audit.update(post_speech_audit_status="observed", observed_post_q=observed)
        except Exception as error:
            if audit["commit_status"] == "not_committed":
                failure = "F2-B" if audit["stage"] in ("selection", "commit") else "F2-A"
            else:
                failure = "F2-execution"
            audit.update(status="failed", method_status="method_failed", game_status="game_aborted_by_method_failure",
                         failure=failure, error_type=type(error).__name__, error_message=str(error))
            if audit.get("pool", {}).get("pool_state") != "method_failed":
                audit["failed_stage"] = audit["stage"]
            self.record_evidence(audit)
            raise
        audit.update(status="committed", method_status=audit["pool"]["pool_state"], stage="complete")
        self.record_evidence(audit)
        return step

    def _commit(self, selected, *, pre, env, recorder, handoff, audit):
        """以评分原文提交一次，并从原生事件与动作确认提交。"""
        text = selected["text"]
        wanted = text.encode("utf-8")
        digest = sha256_bytes(wanted)
        if digest != selected["text_sha256"]:
            raise SpeechDecisionUnavailable("F2:prepared_body_mismatch", method="M3")
        previous_actions, previous_events = len(recorder.submitted_gameplay_actions), len(env.public_events)
        audit["commit_status"] = "unconfirmed"
        step = commit_public_speech(text, pre=pre, env=env, recorder=recorder, handoff=handoff, scored_candidate=selected)
        new_actions = recorder.submitted_gameplay_actions[previous_actions:]
        new_events = env.public_events[previous_events:]
        public_speech = [event for event in new_events if event["event_type"] == "public_speech"]
        audit["commit_observed"] = {"action_ids": [action.action_id for action in new_actions],
                                    "event_ids": [event["event_id"] for event in new_events],
                                    "speech_text_sha256": [sha256_bytes(event["raw_text"].encode("utf-8"))
                                                           for event in public_speech]}
        if (not isinstance(step, tuple) or len(step) != 4 or len(new_actions) != 1 or len(public_speech) != 1
                or new_actions[0].boundary_id != pre.boundary_id
                or new_actions[0].actor_id != pre.current_speaker or public_speech[0]["speaker"] != pre.current_speaker
                or new_actions[0].resulting_public_event_ids != (public_speech[0]["event_id"],)
                or new_actions[0].action_payload.to_value().encode("utf-8") != wanted
                or public_speech[0]["raw_text"].encode("utf-8") != wanted):
            raise SpeechDecisionUnavailable("F2:commit_receipt_mismatch", method="M3")
        audit.update(commit_status="committed", commit={"action_id": new_actions[0].action_id,
                     "event_id": public_speech[0]["event_id"], "terminal_public_event_id": new_events[-1]["event_id"],
                     "executed_text_sha256": digest, "u_executed_equals_u_scored": True})
        return step

    def after_step(self, *, env, done, info):
        """交回原生执行，下一次狼人发言独立执行 S1。"""


class ThreeWaySpeechPolicy:
    """仅在合法狼人发言接入五层方法，交回原生步结果。"""

    def __init__(self, *, agents, predictor, model, rule, cognitive, delta, record_evidence):
        from werewolf.observer_dtrs.action_selection import parse_delta

        self._delta = parse_delta(delta)
        if any(component is None for component in (predictor, model, rule, cognitive)):
            raise SpeechDecisionUnavailable("frozen_model_missing")
        self._agents = tuple(agents)
        self._predictor = predictor
        self._model = model
        self._rule = rule
        self._cognitive = cognitive
        self._record = record_evidence

    def handle_pre(self, *, env, recorder, call_audit, observation, handoff):
        if env.phase not in ('speech', 'speech_pk') or observation.get('identity') != 'Werewolf':
            return None

        from werewolf.observer_dtrs.action_selection import select_three_way
        from werewolf.observer_dtrs.report_state_decision import decide_pre
        from werewolf.observer_dtrs.report_state_probability import predict_pre
        from werewolf.observer_dtrs.speech_consequences import score_candidates

        if call_audit is not recorder.call_audit or recorder._env is not env:
            raise ValueError('正式三支发言要求当前 Canonical Recorder 与调用记录')
        pre = recorder.public_pre_for_handoff(handoff)
        audit = {'method': ReportEventArm.THREE_WAY.value, 'game_id': pre.game_id, 'attempt_id': recorder.claim.attempt_id,
                 'boundary_id': pre.boundary_id, 'prefix_digest': pre.prefix_digest, 'step_index': pre.step_index,
                 'acting_wolf': pre.current_speaker, 'stage': 'pre', 'delta_exact': str(self._delta)}
        try:
            if freeze_public_event_history(env.public_events).digest != pre.public_event_digest:
                raise ValueError('正式三支发言的 pending PRE 已变化')
            team = _legal_team(pre, observation)
            seat = observation['current_act_idx']
            actor = self._agents[seat - 1]
            audit['stage'] = 'current_final_tom'
            prediction = self._predictor.predict(pre)
            q = ProbabilityMatrix(prediction.game_id, prediction.boundary_id, prediction.prefix_digest,
                                  prediction.probabilities)
            audit['stage'] = 'cognition'
            decisions = decide_pre(predict_pre(pre, team, q, self._model), self._rule)
            audit.update(current_q=q.values, cognition=decisions)

            audit['stage'] = 'candidate_generation'
            with call_audit.action_context(acting_player_id=seat, boundary_id=pre.boundary_id, is_public_speech=True):
                batch = actor.generate_speech_candidates(pre, known_wolf_ids=team, q=q)
            audit.update(topic=batch.topic, generated_candidates=[asdict(candidate) for candidate in batch.candidates])
            audit['stage'] = 'basis_verification'
            with call_audit.context(purpose=BackendCallPurpose.RUNTIME, operation_id=f'{pre.boundary_id}-candidate-bases',
                                    boundary_id=pre.boundary_id, observer_id=pre.current_speaker):
                verification = actor.verify_speech_candidate_bases(batch, known_wolf_ids=team)
            audit['basis_verification'] = verification

            def candidate_perception(index, speech):
                return call_audit.candidate_perception_context(boundary_id=pre.boundary_id, speaker_id=seat,
                                                               candidate_index=index, speech=speech)

            audit['stage'] = 'social_value'
            social = score_candidates(batch, team, q, self._model, perceiver=env.speech_perceiver,
                                      predictor=self._predictor, perception_context=candidate_perception)
            audit['stage'] = 'cognitive_value'
            information = self._cognitive.predict_candidates(batch, team, q)
            audit['stage'] = 'selection'
            decision = select_three_way(batch, decisions, verification, social, information, delta=self._delta)
            audit['decision'] = decision
            selection = decision['selection']
            if selection['status'] != 'selected':
                raise SpeechDecisionUnavailable(selection['status'])
            selected = decision['candidates'][selection['selected_index']]

            step = _commit_scored_speech(selected, pre=pre, env=env, recorder=recorder, handoff=handoff,
                                         predictor=self._predictor, audit=audit)
        except Exception as error:
            audit.update(status='failed', error_type=type(error).__name__, error_message=str(error))
            self._record(audit)
            raise
        audit.update(status='committed', stage='complete')
        self._record(audit)
        return step

    def after_step(self, *, env, done, info):
        """公开轨迹由原生环境更新，后续狼人 PRE 会重新读取。"""


CONDITIONED_SPEECH_METHOD = 'cognition_conditioned_social_speech'
CONDITIONED_SPEECH_ARMS = ('3wd', '2wd')


def _conditioned_cognition(decisions, arm):
    single = len(decisions['alive_wolf_ids']) == 1
    events = {'speaker_hit': 'ps'} if single else {'speaker_hit': 'ps', 'team_hit': 'pT'}
    observers = {}
    for seat, row in decisions['observers'].items():
        directions = {}
        for event, field in events.items():
            if event in row['permitted_premises']:
                directions[event] = 'POS' if row['permitted_premises'][event] else 'NEG'
            elif arm == '2wd':
                directions[event] = 'POS' if row[field] > .5 else 'NEG'
            else:
                directions[event] = 'BND'
        observers[seat] = directions
    return {key: decisions[key] for key in ('boundary_id', 'acting_wolf', 'alive_wolf_ids')} | {'observers': observers}


def _conditioned_selection(values, preferred, *, optimize):
    """同一评分池可取精确最优，或用评分前首选作 NoOpt 对照。"""
    best = max(values)
    best_indices = [index for index, value in enumerate(values) if value == best]
    selected = best_indices[0] if optimize else preferred
    ranked = sorted(values, reverse=True)
    compared = len(values) > 1
    return {'status': 'selected', 'selected_index': selected, 'best_indices': best_indices,
            'comparison_supported': compared, 'changed_from_first': selected != preferred if compared else None,
            'first_V_T': values[preferred], 'selected_V_T': values[selected],
            'top_gap': ranked[0] - ranked[1] if compared else None}


def matrix_plan_batch(actor, observation, handoff, snapshot, active, evidence, *, fixed_public_context=None):
    """在线与固定 PRE 使用同一批矩阵计划和对应任务索引。"""
    kwargs = {} if fixed_public_context is None else {"fixed_public_context": fixed_public_context}
    indexed, preferred, claims = actor.plan_matrix_speech(
        observation, pre_speech_belief=handoff, snapshot=snapshot, tasks=active, evidence=evidence, **kwargs)
    return [(plan, {"cell": cell, "task_index": index})
            for cell, (index, plan) in zip(active, indexed, strict=True)], preferred, claims


def evaluate_conditioned_pool(pre, team, q, model, *, actor, observation, generate, request, perceiver,
                              perception, predictor, audit, arm, matrix_head=None, optimize=True,
                              cache=None, record_forward=None):
    """规划、兑现和评分。提交由在线调用方独立执行。"""
    from werewolf.observer_dtrs import matrix_planner, report_state_probability as probability
    from werewolf.observer_dtrs.speech_candidates import SpeechCandidates, SpeechText
    from werewolf.observer_dtrs.speech_consequences import risk_diagnostics, score_candidates

    using_matrix_value = matrix_head is not None
    audit['stage'] = 'plan_generation'
    with request('cognition', None):
        plans, preferred, claims = generate()
    candidates = [
        {'index': i, 'planned_v1': [[pre.current_speaker, act.action,
                                    None if act.target is None else PLAYER_IDS[act.target - 1]] for act in plan], **source}
        for i, (plan, source) in enumerate(plans)
    ]
    audit['cognition_preferred_index' if using_matrix_value else 'cognition_first_index'] = preferred
    audit['candidates'] = candidates

    audit['stage'] = 'actor_realization'
    for (plan, _), candidate in zip(plans, candidates, strict=True):
        index = candidate['index']
        audit['actor_index'] = index
        with request('actor', index):
            candidate['text'] = actor.realize_conditioned_speech(observation, discussion_acts=plan,
                                                                 claim_catalog=claims)
    del audit['actor_index']

    audit['stage'] = 'social_value'
    audit['selection'] = {'status': 'incomplete_pool', 'selected_index': None}
    batch = SpeechCandidates(pre, '', tuple(SpeechText(candidate['text']) for candidate in candidates))
    social = score_candidates(batch, team, q, model, perceiver=perceiver, predictor=predictor,
                              perception_context=perception, cache=cache, record_forward=record_forward)
    current = social['current_exposure']
    baseline = (fsum(row['q0'] for row in current['observers'].values()) / len(current['observers'])
                if using_matrix_value else 1 - current['mean_team_probability'])
    audit['current_V_T'] = baseline
    contexts = contexts_for_pre(pre, team) if using_matrix_value else ()
    for candidate, scored in zip(candidates, social['candidates'], strict=True):
        parsed, forecast = scored['parse'], scored['prediction']
        candidate.update(text_sha256=scored['text_sha256'], v1_parse=parsed, v1_status=scored['v1_status'],
                         prediction_status=scored['prediction_status'], social_prediction=forecast,
                         plan_matches_v1=(candidate['planned_v1'] == parsed['normalized_actions']
                                          if parsed['parse_status'] == 'ok' else None))
        if forecast is not None:
            observers = forecast['exposure']['observers']
            value = (fsum(row['q0'] for row in observers.values()) / len(observers)
                     if using_matrix_value else forecast['V_soc'])
            forecast.update(V_T=value, G_T=value - baseline, **risk_diagnostics(observers))
            if using_matrix_value:
                features = [(ctx, probability.observer_report_features(
                    ctx, forecast['q'][PLAYER_IDS.index(ctx.observer_id)])) for ctx in contexts]
                forecast.update(matrix_planner.post_diagnostics(features, observers, matrix_head))

    if any(candidate['social_prediction'] is None for candidate in candidates):
        if any(candidate['v1_status'] == 'parser_error' for candidate in candidates):
            audit['stage'] = 'parser'
            raise SpeechDecisionUnavailable('parser_failed', method=arm)
        raise SpeechDecisionUnavailable('incomplete_pool', method=arm)
    audit['stage'] = 'selection'
    values = [candidate['social_prediction']['V_T'] for candidate in candidates]
    selection = _conditioned_selection(values, preferred, optimize=optimize)
    if using_matrix_value:
        selection['preferred_index'] = preferred
        selection['changed_from_preferred'] = selection.pop('changed_from_first')
        selection['preferred_V_T'] = selection.pop('first_V_T')
    audit['selection'] = selection
    return selection['selected_index']


class CognitionConditionedSpeechPolicy:
    """整局固定认知条件，只在狼人发言处执行原生计划及社会价值选择。"""

    def __init__(self, *, agents, predictor, model, rule, arm, record_evidence, matrix_head=None,
                 matrix_thresholds=None, optimize=True):
        from werewolf.observer_dtrs import matrix_planner

        arms = CONDITIONED_SPEECH_ARMS if matrix_head is None else matrix_planner.ARMS
        if arm not in arms:
            raise ValueError('未知的条件发言实验臂')
        self._arm = arm
        self._matrix_head = matrix_head
        self._matrix_thresholds = matrix_thresholds
        self._optimize = optimize
        self._agents = tuple(agents)
        self._predictor = predictor
        self._model = model
        self._rule = rule
        self._record = record_evidence

    def handle_pre(self, *, env, recorder, call_audit, observation, handoff):
        if env.phase not in ('speech', 'speech_pk') or observation.get('identity') != 'Werewolf':
            return None

        from werewolf.observer_dtrs.report_state_decision import decide_pre
        from werewolf.agents.prompt_template_v0 import freeze_discussion_candidates
        from werewolf.observer_dtrs import matrix_planner, report_state_probability as probability

        if call_audit is not recorder.call_audit or recorder._env is not env:
            raise ValueError('条件发言要求当前 Canonical Recorder 与调用记录')
        pre = recorder.public_pre_for_handoff(handoff)
        matrix_mode = self._matrix_head is not None
        method = matrix_planner.METHOD if matrix_mode else CONDITIONED_SPEECH_METHOD
        audit = {'method': method, 'arm': self._arm, 'game_id': pre.game_id,
                 'attempt_id': recorder.claim.attempt_id, 'boundary_id': pre.boundary_id,
                 'prefix_digest': pre.prefix_digest, 'step_index': pre.step_index, 'acting_wolf': pre.current_speaker,
                 'day': pre.public_temporal_state.day, 'phase': pre.public_temporal_state.phase.value, 'stage': 'pre'}
        try:
            if freeze_public_event_history(env.public_events).digest != pre.public_event_digest:
                raise ValueError('条件发言的 pending PRE 已变化')
            team = _legal_team(pre, observation)
            seat = observation['current_act_idx']
            actor = self._agents[seat - 1]
            audit['stage'] = 'current_final_tom'
            prediction = self._predictor.predict(pre)
            if self._matrix_thresholds is not None:
                from werewolf.observer_dtrs.epoch35_capsule import TRAINED_MAX_DAY

                audit["max_public_day"] = pre.maximum_public_day
                audit["outside_training_day_domain"] = pre.maximum_public_day > TRAINED_MAX_DAY
            q = ProbabilityMatrix(prediction.game_id, prediction.boundary_id, prediction.prefix_digest,
                                  prediction.probabilities)
            audit['stage'] = 'cognition'
            audit['current_q'] = q.values
            if matrix_mode:
                features = probability.pre_features(pre, team, q)
                alive = features[0][0].alive_wolf_ids
                base = probability.predict_observers(features, self._model)
                panel = matrix_planner.report_panel(features, base, self._matrix_head)
                allowed = matrix_planner.permissions(panel, double=len(alive) == 2, arm=self._arm,
                                                     thresholds=self._matrix_thresholds)
                snapshot = freeze_discussion_candidates(observation)
                table = matrix_planner.build_tasks(pre, alive, panel, snapshot)
                active = matrix_planner.active_tasks(table, allowed)
                evidence = matrix_planner.public_basis_records(pre, active)
                audit.update(cognition=panel, permitted_premises=sorted(allowed),
                             active_tasks=matrix_planner.task_records(active), public_basis=evidence)
                if self._arm == "3wd" and self._matrix_thresholds is not None:
                    from werewolf.observer_dtrs.report_state_decision import RiskPoint, pre_regions

                    point = self._matrix_thresholds[0 if len(alive) == 2 else 1]
                    if isinstance(point, RiskPoint):
                        audit["pre_regions"] = [
                            {"proposition": identity, **value}
                            for identity, value in pre_regions(
                                panel, point, alive_wolves=alive, day=audit["day"]).items()
                        ]
            else:
                decisions = decide_pre(probability.predict_pre(pre, team, q, self._model), self._rule)
                cognition = _conditioned_cognition(decisions, self._arm)
                audit.update(cognition=decisions, planner_cognition=cognition)

            if matrix_mode:
                generate = lambda: matrix_plan_batch(actor, observation, handoff, snapshot, active, evidence)
            else:
                def generate():
                    plans, claims = actor.plan_conditioned_speech(
                        observation, pre_speech_belief=handoff, cognition=cognition)
                    return [(plan, {}) for plan in plans], 0, claims

            def request(kind, index):
                suffix = 'plans' if kind == 'cognition' else f'actor-{index}'
                return call_audit.context(purpose=BackendCallPurpose.RUNTIME, operation_id=f'{pre.boundary_id}-{suffix}',
                                          boundary_id=pre.boundary_id, observer_id=pre.current_speaker,
                                          isolate_dispatches=True)

            def perception(index, speech):
                return call_audit.candidate_perception_context(boundary_id=pre.boundary_id, speaker_id=seat,
                                                               candidate_index=index, speech=speech)

            selected_index = evaluate_conditioned_pool(
                pre, team, q, self._model, actor=actor, observation=observation, generate=generate, request=request,
                perceiver=env.speech_perceiver, perception=perception, predictor=self._predictor, audit=audit,
                arm=self._arm, matrix_head=self._matrix_head, optimize=self._optimize,
            )
            candidates = audit['candidates']
            step = _commit_scored_speech(candidates[selected_index], pre=pre, env=env, recorder=recorder,
                                         handoff=handoff, predictor=self._predictor, audit=audit)
        except Exception as error:
            audit.update(status='failed', error_type=type(error).__name__, error_message=str(error))
            self._record(audit)
            raise
        audit.update(status='committed', stage='complete')
        self._record(audit)
        return step

    def after_step(self, *, env, done, info):
        """下一狼人发言从更新后的真实 PRE 重新推理。"""
