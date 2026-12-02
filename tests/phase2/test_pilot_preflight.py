"""Gameplay 的 Smoke 内容校验与受控 Q 前置检查。"""

from types import SimpleNamespace

from werewolf.artifact_io import publish_artifact, canonical_json_bytes, canonical_jsonl_bytes, sha256_bytes
from werewolf.interventions.online.preflight import _frozen_q_runtime_ready, _smoke_v3_gate


def test_q_seal_string_on_duck_typed_predictor_is_not_frozen_runtime():
    from types import SimpleNamespace
    from scripts.qwen3_gameplay_predictor import SEAL_DIGEST
    assert not _frozen_q_runtime_ready(SimpleNamespace(
        seal_digest=SEAL_DIGEST, predict=lambda *_: []))

def test_online_smoke_preflight_requires_real_passed_gate_and_mapper_lineage(tmp_path,
                                                                              monkeypatch):
    import scripts.run_phase2_language_smoke as smoke
    from werewolf.interventions.language.semantics import LANGUAGE_VERSION
    from werewolf.interventions.actions import CONTRACT_VERSION
    mapper_digest = "a" * 64
    cases = [{"game_id": f"g{i}", "boundary_id": f"b{i}"} for i in range(58)]
    selection_digest = sha256_bytes(canonical_json_bytes(cases))
    monkeypatch.setattr(smoke, "EXPECTED_CASE_SELECTION_DIGEST", selection_digest)
    manifest = {
        "artifact_type": "phase2_language_execution_smoke",
        "schema_version": smoke.VERSION, "study_name": smoke.NAME,
        "language_semantic_version": LANGUAGE_VERSION,
        "action_contract_version": CONTRACT_VERSION,
        "final_mapper_manifest_digest": mapper_digest,
        "case_selection": {"digest": selection_digest,
                           "count": 58},
    }
    payloads = {"selected_cases.json": canonical_json_bytes(cases),
                "case_executions.jsonl": canonical_jsonl_bytes([{}] * 58)}
    failed = publish_artifact(tmp_path / "failed", manifest_fields=manifest,
        files={**payloads, "metrics.json": canonical_json_bytes({
            "overall": {"case_count": 58},
            "gate": {"passed": False, "checks": {"valid": False}}})})
    assert not _smoke_v3_gate(failed.path, failed.manifest_digest, mapper_digest)
    passed = publish_artifact(tmp_path / "passed", manifest_fields=manifest,
        files={**payloads, "metrics.json": canonical_json_bytes({
            "overall": {"case_count": 58},
            "gate": {"passed": True, "checks": {"valid": True}}})})
    assert _smoke_v3_gate(passed.path, passed.manifest_digest, mapper_digest)
    assert not _smoke_v3_gate(passed.path, "0" * 64, mapper_digest)
    assert not _smoke_v3_gate(passed.path, passed.manifest_digest, "b" * 64)
