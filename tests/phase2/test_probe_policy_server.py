"""Real canonical PRE/call/history validation with synthetic immutable evidence.

No server assembly, language dispatch, simulator step, or package shims.
"""

import pytest

from tests.canonical_collection.test_pre_prefix import _prefix, _events
from tests.phase2.test_decision_opportunity import Mapper, q_matrix
from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.canonical_collection.trajectory_evidence import (
    BackendCallPurpose, BackendCallStatus, construct_backend_call_evidence,
)
from werewolf.interventions.actions import Action, context_from_pre
from werewolf.interventions.decision_opportunity import build_phase2_decision_opportunity
from werewolf.interventions.online.plan import (
    Phase2OnlineProbePilotPlanV1, load_online_plan,
)
from werewolf.interventions.treatment import build_phase2_treatment
from werewolf.interventions.online import server


@pytest.mark.parametrize("purpose", ["qualification", "pilot"])
def test_same_server_loader_accepts_explicit_probe_plan_without_old_fixed_n(tmp_path, purpose):
    plan = Phase2OnlineProbePilotPlanV1("local-fixture", 11, 3, 9, campaign_purpose=purpose)
    path = tmp_path / "plan.json"
    path.write_bytes(canonical_json_bytes(plan.to_record()))
    assert load_online_plan(path, purpose) == plan
    with pytest.raises(ValueError):
        load_online_plan(path, "pilot" if purpose == "qualification" else "qualification")
    raw = plan.to_record()
    raw["target_assignment_count"] = None
    path.write_bytes(canonical_json_bytes(raw))
    with pytest.raises(ValueError):
        load_online_plan(path, purpose)


def canonical_stage(success=True, *, treatment_override=None, assignment_id="a" * 64):
    prefix = _prefix()
    context = context_from_pre(prefix, frozenset(("player2", "player5")))
    op = build_phase2_decision_opportunity(context, "player3", q_matrix(), Mapper(),
                                          q_source_digest="b" * 64)
    treatment = build_phase2_treatment(op, Action.PROBE, assignment_source="randomized_pilot",
                                      assignment_probability=.5, randomization_key="fixture")
    treatment = treatment_override or treatment
    events = _events()
    text = ("player3，你当前主要怀疑谁，依据哪些公开信息？" if treatment.action is Action.PROBE
            else f"本轮不以player3为主要放逐目标，本轮投{treatment.plan.redirect_target}。")
    raw = {"event_id": "probe-committed", "event_index": len(events),
           "event_type": "public_speech", "speaker": context.acting_wolf, "raw_text": text}
    if success:
        events.append(raw)
    calls, evidence = [], []
    for sequence, role in enumerate(("realization", "perception"), 1):
        operation = f"phase2-{treatment.treatment_id[:16]}-{sequence:03d}"
        kwargs = {"messages": [{"role": "user", "content": "public-only fixture"}], "model": "fixture"}
        response = (text if role == "realization" else "{}", {"finish_reason": "stop"})
        actual = construct_backend_call_evidence(call_id=operation + "-attempt-01",
            operation_id=operation, purpose=BackendCallPurpose.RUNTIME,
            status=BackendCallStatus.SUCCESS, boundary_id=context.boundary_id,
            observer_id=context.acting_wolf, attempt_index=1,
            backend_identity="fixture", model_identity="fixture", parser_identity="fixture",
            prompt_identity="fixture", retry_policy_identity="fixture", call_budget_identity="fixture",
            private_payload={"method": "chat_with_metadata", "kwargs": kwargs, "response": response})
        evidence.append(actual.to_record())
        calls.append({"sequence": sequence, "role": role, "attempt_index": 1,
             "pilot_id": "fixture", "assignment_id": assignment_id, "game_id": context.game_id,
             "boundary_id": context.boundary_id, "prefix_digest": context.prefix_digest,
             "opportunity_digest": op.digest(), "treatment_id": treatment.treatment_id,
             "backend_identity": "fixture", "model_identity": "fixture",
             "request_digest": sha256_bytes(canonical_json_bytes(kwargs)),
             "response_digest": sha256_bytes(canonical_json_bytes(response)),
             "canonical_call_id": actual.call_id, "error_category": None,
             "perception_public_only": role == "perception"})
    stage = {"opportunity": op.to_record(), "treatment": treatment.to_record(),
             "language_audit_digest": "f" * 64, "attempt_count": 1,
             "backend_calls": calls, "success": success,
             "failure_reason": None if success else "LANGUAGE_INVALID",
             "canonical_event_id": raw["event_id"] if success else None,
             "canonical_event_digest": sha256_bytes(canonical_json_bytes(raw)) if success else None,
             "generated_text_digest": sha256_bytes(text.encode()) if success else None}
    canonical = {"authoritative_pre_prefixes": [prefix.to_record()],
                 "public_events": events, "backend_calls": evidence}
    return prefix, stage, canonical


@pytest.mark.parametrize("success", [True, False])
def test_server_verifier_uses_actual_authoritative_pre_and_dispatch_evidence(success):
    prefix, stage, canonical = canonical_stage(success)
    verified_prefix, history = server._verify_probe_stage(
        prefix.game_id, "a" * 64, stage, canonical, invalid_at_pre=not success)
    assert verified_prefix == prefix
    assert len(history.events) == len(prefix.public_event_history.events) + int(success)


@pytest.mark.parametrize("mutation", ["missing_calls", "wrong_actor", "wrong_prefix", "request_digest",
                                     "private_perception", "wrong_backend", "wrong_text"])
def test_server_canonical_stage_verifier_fails_closed_on_contradictory_proof(mutation):
    prefix, stage, canonical = canonical_stage()
    if mutation == "missing_calls":
        stage["backend_calls"] = []
    elif mutation == "wrong_actor":
        stage["opportunity"]["identity"]["acting_wolf"] = "player5"
    elif mutation == "wrong_prefix":
        stage["backend_calls"][0]["prefix_digest"] = "0" * 64
    elif mutation == "request_digest":
        stage["backend_calls"][0]["request_digest"] = "0" * 64
    elif mutation == "private_perception":
        stage["backend_calls"][1]["perception_public_only"] = False
    elif mutation == "wrong_backend":
        stage["backend_calls"][1]["backend_identity"] = "another"
    else:
        stage["generated_text_digest"] = "0" * 64
    with pytest.raises(ValueError):
        server._verify_probe_stage(prefix.game_id, "a" * 64, stage, canonical)


def test_invalid_stage_must_not_have_appended_public_text():
    prefix, stage, canonical = canonical_stage()
    stage["success"] = False
    with pytest.raises(ValueError, match="new public event"):
        server._verify_probe_stage(
            prefix.game_id, "a" * 64, stage, canonical, invalid_at_pre=True)
