"""Gameplay 重用的冻结资格、源材料和合法 PRE 推理预验。"""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from werewolf.artifact_io import (
    ArtifactEnvelope, canonical_json_bytes, open_artifact_envelope, read_artifact_file, sha256_bytes,
)
from werewolf.interventions.language.semantics import LANGUAGE_VERSION
from werewolf.interventions.online import plan as online_plan
from werewolf.interventions.online.plan import Phase2OnlineTerminalPilotPlanV1, digest, read_json


PINS = online_plan.REPO / "configs/phase2/online-terminal-runtime-pins-v1.json"


@dataclass(frozen=True)
class FrozenArtifactRequirement:
    path: Path
    artifact_type: str
    schema_version: str
    manifest_digest: str

    def __post_init__(self):
        if (not isinstance(self.path, Path)
                or any(not isinstance(value, str) or not value for value in (
                    self.artifact_type, self.schema_version, self.manifest_digest))
                or len(self.manifest_digest) != 64
                or any(character not in "0123456789abcdef"
                       for character in self.manifest_digest)):
            raise ValueError("frozen artifact requires type, schema, and manifest digest")


def qualification_inputs():
    """Pins are pointers to verified completed evidence, not copied runtime artifacts."""
    from werewolf.artifact_io import read_artifact_file, verify_artifact
    from werewolf.canonical_collection.attempt_ledger import collection_plan_from_record
    from werewolf.interventions.online.runner import ARTIFACT_VERSION, QUALIFICATION_NAME
    pins = read_json(PINS)
    if pins["schema_version"] != "phase2_online_campaign_runtime_pins_v1":
        raise ValueError("invalid runtime pins schema")
    artifact = verify_artifact(Path(pins["qualification_artifact"]),
        expected_artifact_type="phase2_online_terminal_pilot", expected_schema_version=ARTIFACT_VERSION)
    manifest = artifact.manifest
    if (artifact.manifest_digest != pins["qualification_manifest_digest"]
            or manifest["study_name"] != QUALIFICATION_NAME
            or manifest["campaign_purpose"] != "qualification"
            or manifest["completion_status"] != "COMPLETE"):
        raise ValueError("completed qualification provenance differs")
    bound = read_json(pins["qualification_run_inputs"])
    if (bound["inputs_digest"] != pins["qualification_inputs_digest"]
            or bound["inputs_digest"] != digest({k: v for k, v in bound.items() if k != "inputs_digest"})
            or manifest["server_run_provenance"]["inputs_digest"] != bound["inputs_digest"]
            or manifest["source_provenance"]["commit"] != bound["source_commit"]):
        raise ValueError("qualification run_inputs binding differs")
    raw = bound["pilot_plan"]
    plan = Phase2OnlineTerminalPilotPlanV1(raw["pilot_id"], raw["assignment_seed"],
        campaign_purpose=raw["campaign_purpose"], max_games_attempted=raw["max_games_attempted"])
    support = json.loads(read_artifact_file(artifact, "metrics/support.json"))
    game = collection_plan_from_record(bound["canonical_game_plan"])
    if (plan.campaign_purpose != "qualification" or raw != plan.to_record()
            or json.loads(read_artifact_file(artifact, "pilot_plan.json")) != raw
            or manifest["pilot_plan_digest"] != plan.digest()
            or game.collection_id != plan.pilot_id or game.source_revision != bound["source_commit"]
            or manifest["server_run_provenance"]["game_plan_digest"] != game.plan_digest
            or support["estimator_eligible"] is not False
            or support["games_assigned"] != plan.target_assignment_count
            or Path(bound["paths"]["destination"]).resolve() != artifact.path.resolve()
            or Path(pins["qualification_run_inputs"]).resolve() !=
               Path(bound["paths"]["work_directory"]).resolve() / "run_inputs.json"):
        raise ValueError("qualification plan/population lineage differs")
    for field, manifest_field in (("mapper_manifest_digest", "mapper_artifact_digest"),
                                  ("reference_tables_digest", "reference_artifact_digest"),
                                  ("smoke_v3_manifest_digest", "smoke_v3_manifest_digest"),
                                  ("q_seal_digest", "q_source_digest")):
        if bound[field] != manifest[manifest_field]:
            raise ValueError(f"qualification {field} lineage differs")
    return pins, bound, artifact


def _verify_frozen_artifacts(requirements: tuple[FrozenArtifactRequirement, ...]):
    """逐一核验全部 payload，仅在本次调用内保留原始字节供专用检查复用。"""
    if not requirements or any(not isinstance(item, FrozenArtifactRequirement)
                               for item in requirements):
        return None
    verified = {}
    try:
        for item in requirements:
            key = (Path(item.path), item.artifact_type, item.schema_version, item.manifest_digest)
            if key in verified:
                continue
            artifact = open_artifact_envelope(
                item.path, expected_artifact_type=item.artifact_type,
                expected_schema_version=item.schema_version)
            if artifact.manifest_digest != item.manifest_digest:
                return None
            payloads = {name: read_artifact_file(artifact, name)
                        for name in artifact.manifest["file_table"]}
            verified[key] = artifact, payloads
    except (OSError, TypeError, ValueError, KeyError, RuntimeError):
        return None
    return verified


def _frozen_q_runtime_ready(predictor, *, controlled=False) -> bool:
    """仅认可完成身份握手的明确实现；Capsule 目前只可用于受控预验。"""
    try:
        from werewolf.observer_dtrs.final_tom_client import CapsuleGameplayPredictor
        if type(predictor) is CapsuleGameplayPredictor:
            predictor.require_ready(controlled=controlled)
            return True
        from scripts.qwen3_gameplay_predictor import (
            FIT_DIGEST, SEAL_DIGEST, Qwen3GameplayPredictorClient,
        )
        return (type(predictor) is Qwen3GameplayPredictorClient
                and predictor.fit_digest == FIT_DIGEST
                and predictor.seal_digest == SEAL_DIGEST
                and isinstance(predictor._process, subprocess.Popen)
                and predictor._process.poll() is None)
    except (ImportError, AttributeError, OSError, ValueError, TypeError, KeyError):
        return False


def assess_capsule_q_interface(predictor, prefix) -> dict:
    """仅检验受控公共 PRE 的 Q 接口，不声称整套游戏/策略预验通过。"""
    from werewolf.observer_dtrs.final_tom_client import CapsuleGameplayPredictor
    from werewolf.tom.final_capacity import derived_capacity, validate_final_pre
    if type(predictor) is not CapsuleGameplayPredictor or not _frozen_q_runtime_ready(predictor, controlled=True):
        raise ValueError('qualified controlled capsule client required')
    from werewolf.interventions.online.runner import predict_q, predictor_source_digest
    plan = validate_final_pre(prefix, derived_capacity(1024))
    q = predict_q(predictor, prefix, controlled=True)
    return {'status': 'CONTROLLED_Q_INTERFACE_PASS', 'scope': predictor.identity['scope'],
            'online_gameplay_ready': False, 'full_campaign_preflight_passed': False,
            'blockers': ['CAPSULE_ONLINE_SCOPE_NOT_QUALIFIED'],
            'pre': {'game_id': prefix.game_id, 'boundary_id': prefix.boundary_id,
                    'prefix_digest': prefix.prefix_digest, 'plan_digest': plan.plan_digest,
                    'token_count': plan.token_count},
            'Q': q, 'q_source_digest': predictor_source_digest(predictor),
            'prediction_evidence': predictor.last_prediction,
            'q_execution_identity': predictor.identity}


def _smoke_v3_gate(path: Path | None, digest: str | None,
                   mapper_digest: str | None, verified_artifacts=None) -> ArtifactEnvelope | None:
    """返回通过内容校验的 Smoke Artifact，供同次 Source 校验使用。"""
    if path is None or digest is None:
        return None
    try:
        from scripts.run_phase2_language_smoke import (
            EXPECTED_CASE_SELECTION_DIGEST, NAME, VERSION,
        )
        from werewolf.interventions.actions import CONTRACT_VERSION
        key = (Path(path), "phase2_language_execution_smoke", VERSION, digest)
        artifacts = verified_artifacts
        if artifacts is None or key not in artifacts:
            artifacts = _verify_frozen_artifacts((FrozenArtifactRequirement(*key),))
        if artifacts is None:
            return None
        artifact, payloads = artifacts[key]
        if (artifact.path, artifact.manifest["artifact_type"], artifact.manifest["schema_version"],
                artifact.manifest_digest) != key:
            return None
        selected = artifact.manifest["case_selection"]
        selected_cases = json.loads(payloads["selected_cases.json"])
        executions = payloads["case_executions.jsonl"].splitlines()
        metrics = json.loads(payloads["metrics.json"])
        gate = metrics["gate"]
        if (artifact.manifest["study_name"] == NAME
                and artifact.manifest["language_semantic_version"] == LANGUAGE_VERSION
                and artifact.manifest["action_contract_version"] == CONTRACT_VERSION
                and artifact.manifest["final_mapper_manifest_digest"] == mapper_digest
                and selected["digest"] == EXPECTED_CASE_SELECTION_DIGEST
                and selected["count"] == 58
                and len(selected_cases) == len(executions) == 58
                and len({(row["game_id"], row["boundary_id"])
                         for row in selected_cases}) == 58
                and sha256_bytes(canonical_json_bytes(selected_cases)) == selected["digest"]
                and metrics["overall"]["case_count"] == 58
                and gate["passed"] is True
                and bool(gate["checks"])
                and all(value is True for value in gate["checks"].values())):
            return artifact
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, ImportError):
        return None
    return None
