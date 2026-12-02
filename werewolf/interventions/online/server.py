"""Gameplay 重用的 Smoke Source 和 Probe 证据校验。"""

import re

from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.canonical_collection.game_bundle import _backend_call_from_record, _prefix_from_record
from werewolf.canonical_collection.public_history import freeze_public_event_history
from werewolf.interventions.online.plan import probe_opportunity_from_record


def _verify_smoke_source(repo, artifact):
    """Additional CLI lineage check; never relax the existing smoke gate."""
    from scripts.run_phase2_language_smoke import SOURCE_FILES
    source = artifact.manifest["source"]
    if (not re.fullmatch(r"[0-9a-f]{40}", source["commit"])
            or source.get("tracked_worktree_clean") is not True
            or source.get("staged_tracked_changes") is not False
            or any(source["source_sha256"].get(name) !=
                   sha256_bytes((repo / name).read_bytes()) for name in SOURCE_FILES)):
        raise ValueError("Smoke-V3 source bytes differ; rerun Smoke-V3 on the current source")
    return source


def _probe_pre(game_id, opportunity, canonical):
    from werewolf.interventions.actions import context_from_pre

    parsed = probe_opportunity_from_record(opportunity)
    identity = opportunity["identity"]
    prefix = next((_prefix_from_record(row) for row in canonical["authoritative_pre_prefixes"]
                   if row["boundary_id"] == identity["boundary_id"]), None)
    if prefix is None:
        raise ValueError("canonical Probe stage PRE is missing")
    context = context_from_pre(prefix, parsed.legal_context.known_wolves)
    history = freeze_public_event_history(canonical["public_events"])
    if (context != parsed.legal_context or context.game_id != game_id
            or history.to_records()[:len(prefix.public_event_history.events)] !=
               prefix.public_event_history.to_records()):
        raise ValueError("canonical Probe stage PRE differs")
    return prefix, history


def _verify_probe_stage(game_id, assignment_id, stage, canonical, *, invalid_at_pre=False):
    from werewolf.canonical_collection.trajectory_evidence import BackendCallPurpose

    prefix, history = _probe_pre(game_id, stage["opportunity"], canonical)
    identity = stage["opportunity"]["identity"]
    treatment = stage["treatment"]
    calls = stage["backend_calls"]
    expected_actors = [("realization", 1)] + ([("repair", 2)] if stage["attempt_count"] == 2 else [])
    if ([(call["role"], call["attempt_index"]) for call in calls
         if call["role"] in ("realization", "repair")] != expected_actors
            or any(call["role"] not in ("realization", "repair", "perception") for call in calls)
            or (stage["success"] and not any(call["role"] == "perception"
                and call["attempt_index"] == stage["attempt_count"]
                and call["response_digest"] is not None and call["error_category"] is None
                for call in calls))):
        raise ValueError("Probe stage lacks required language dispatch evidence")
    current_attempt = 0
    for call in calls:
        if call["role"] in ("realization", "repair"):
            current_attempt += 1
        if (call["attempt_index"] != current_attempt
                or call["perception_public_only"] is not (call["role"] == "perception")):
            raise ValueError("Probe language attempt/public perception order differs")
    canonical_calls = {row["call_id"]: _backend_call_from_record(row)
                       for row in canonical["backend_calls"]}
    for call in calls:
        actual = canonical_calls[call["canonical_call_id"]]
        private = actual.private_payload.to_value()
        if (call["game_id"] != game_id or call["assignment_id"] != assignment_id
                or call["treatment_id"] != treatment["treatment_id"]
                or call["opportunity_digest"] != treatment["opportunity_digest"]
                or call["boundary_id"] != identity["boundary_id"]
                or call["prefix_digest"] != identity["prefix_digest"]
                or actual.boundary_id != identity["boundary_id"]
                or actual.observer_id != identity["acting_wolf"]
                or actual.purpose != BackendCallPurpose.RUNTIME
                or actual.operation_id != f"phase2-{treatment['treatment_id'][:16]}-{call['sequence']:03d}"
                or actual.backend_identity != call["backend_identity"]
                or actual.model_identity != call["model_identity"]
                or call["request_digest"] != sha256_bytes(canonical_json_bytes(private["kwargs"]))
                or call["response_digest"] != (None if private["response"] is None else
                    sha256_bytes(canonical_json_bytes(private["response"])))):
            raise ValueError("Probe stage sidecar differs from canonical dispatch")
    if stage["success"]:
        event = next((row for row in history.to_records()
                      if row["event_id"] == stage["canonical_event_id"]), None)
        if event is None:
            raise ValueError("Probe canonical committed speech is missing")
        committed = {key: event[key] for key in (
            "event_id", "event_index", "event_type", "speaker", "raw_text")}
        if (event["event_type"] != "public_speech"
                or event["speaker"] != identity["acting_wolf"]
                or event["event_index"] != len(prefix.public_event_history.events)
                or sha256_bytes(canonical_json_bytes(committed)) != stage["canonical_event_digest"]
                or sha256_bytes(event["raw_text"].encode("utf-8")) != stage["generated_text_digest"]):
            raise ValueError("Probe canonical committed speech differs")
    elif invalid_at_pre and history.to_records() != prefix.public_event_history.to_records():
        raise ValueError("invalid Probe stage cannot claim a new public event")
    return prefix, history
