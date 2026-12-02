"""Gameplay 的 Smoke 源字节检查和启动前拒绝。"""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from scripts.collect_games import plan_fields
import scripts.run_phase2_language_smoke as smoke
from tests.phase2.test_decision_opportunity import Mapper
from tests.phase2.test_outcome_and_execution import values
from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, publish_artifact, sha256_bytes
from werewolf.canonical_collection.attempt_ledger import construct_collection_plan
from werewolf.interventions.mapper import runtime as mapper_module
from werewolf.interventions.mapper.final_fit import FINAL_VERSION
from werewolf.interventions.online import server
from werewolf.interventions.online.plan import Phase2OnlineTerminalPilotPlanV1
from werewolf.interventions.outcome import reference_tables_digest
from werewolf.runtime_config import normalize_runtime_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("fault", [None, "language", "realization", "offline", "reader", "historical", "anchor"])
def test_smoke_source_matches_current_layout_and_rejects_old_source(tmp_path, fault):
    sources = {}
    for name in smoke.SOURCE_FILES:
        raw = (ROOT / name).read_bytes()
        sources[name] = sha256_bytes(raw)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    source = {"commit": "f" * 40, "tracked_worktree_clean": True,
              "staged_tracked_changes": False, "source_sha256": sources}
    if fault == "historical":
        historical = "da0cf3a5b00ba73c33ef5227eec1789358876923"
        historical_files = (
            "scripts/run_phase2_language_smoke.py",
            "scripts/phase2_language_realization.py",
            "werewolf/phase2_actions.py",
            "werewolf/phase2_language.py",
            "werewolf/phase2_language_audit.py",
            "werewolf/phase2_mapper_runtime.py",
            "werewolf/phase2_offline.py",
        )
        source["commit"] = historical
        source["source_sha256"] = {
            name: sha256_bytes(subprocess.check_output(
                ["git", "-C", str(ROOT), "show", f"{historical}:{name}"]))
            for name in historical_files
        }
    elif fault == "anchor":
        sources["werewolf/interventions/offline.py"] = "f" * 64
    elif fault is not None:
        relative = {"language": "werewolf/interventions/language/semantics.py",
                    "realization": "werewolf/interventions/language/verified_speech.py",
                    "offline": "werewolf/interventions/offline.py",
                    "reader": "werewolf/interventions/mapper/runtime.py"}[fault]
        path = tmp_path / relative
        path.write_bytes(path.read_bytes() + b"\n# unknown source\n")
    original = deepcopy(source)
    artifact = SimpleNamespace(manifest={"source": source})
    if fault is None:
        assert server._verify_smoke_source(tmp_path, artifact) == original
    else:
        with pytest.raises(ValueError, match="Smoke-V3 source"):
            server._verify_smoke_source(tmp_path, artifact)
    assert artifact.manifest["source"] == original

def _git(path, *args):
    return subprocess.check_output(("git", "-C", str(path), *args), text=True).strip()

def _setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.py").write_text("pass\n")
    for name in smoke.SOURCE_FILES:
        destination = repo / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    head = _git(repo, "rev-parse", "HEAD")
    config_path = ROOT / "configs/runtime/local-qwen35-9b.yaml"
    deployment_path = ROOT / "configs/deployment/qwen35-9b.yaml"
    config = normalize_runtime_config(yaml.safe_load(config_path.read_bytes()))
    count = 10
    plan = Phase2OnlineTerminalPilotPlanV1("test-qualification", 17, campaign_purpose="qualification",
                                          max_games_attempted=count + 2)
    fields = plan_fields({"collection_id": plan.pilot_id, "target_games": 1,
                          "seed_pool_size": count + 2, "call_limit": 10000}, head,
        {"served_model_name": "qwen35-9b",
         "runtime_config_sha256": sha256_bytes(canonical_json_bytes(config)),
         "serve_config_sha256": sha256_bytes(deployment_path.read_bytes())})
    game_plan = construct_collection_plan(ordered_seed_pool=tuple(range(101, 103 + count)), **fields)
    plan_path, game_path = tmp_path / "pilot-plan.json", tmp_path / "game-plan.json"
    plan_path.write_bytes(canonical_json_bytes(plan.to_record()))
    game_path.write_bytes(canonical_json_bytes(game_plan.to_record()))
    mapper_artifact = publish_artifact(tmp_path / "mapper", manifest_fields={
        "artifact_type": "phase2_full_development_oof_mapper", "schema_version": FINAL_VERSION},
        files={"model.json": b"{}"})
    mapper = Mapper()
    mapper.artifact_digest = mapper_artifact.manifest_digest
    mapper.model_digest = "f" * 64
    def load_mapper(path, *, expected_manifest_digest):
        if expected_manifest_digest != mapper.artifact_digest:
            raise ValueError("mapper mismatch")
        return mapper
    monkeypatch.setattr(mapper_module, "load_runtime_mapper", load_mapper)
    cases = [{"game_id": f"g{i}", "boundary_id": f"b{i}"} for i in range(58)]
    selection_digest = sha256_bytes(canonical_json_bytes(cases))
    monkeypatch.setattr(smoke, "EXPECTED_CASE_SELECTION_DIGEST", selection_digest)
    from werewolf.interventions.actions import CONTRACT_VERSION
    from werewolf.interventions.language.semantics import LANGUAGE_VERSION
    smoke_fields = {"artifact_type": "phase2_language_execution_smoke", "schema_version": smoke.VERSION,
        "study_name": smoke.NAME, "action_contract_version": CONTRACT_VERSION,
        "language_semantic_version": LANGUAGE_VERSION, "final_mapper_manifest_digest": mapper.artifact_digest,
        "case_selection": {"digest": selection_digest, "count": 58},
        "source": {"commit": "1" * 40, "tracked_worktree_clean": True,
                   "staged_tracked_changes": False,
                   "source_sha256": {name: sha256_bytes((ROOT / name).read_bytes())
                                     for name in smoke.SOURCE_FILES}}}
    def make_smoke(path, passed):
        return publish_artifact(path, manifest_fields=smoke_fields, files={
            "selected_cases.json": canonical_json_bytes(cases),
            "case_executions.jsonl": canonical_jsonl_bytes([{}] * 58),
            "metrics.json": canonical_json_bytes({"overall": {"case_count": 58},
                "gate": {"passed": passed, "checks": {"valid": passed}}})})
    smoke_artifact = make_smoke(tmp_path / "smoke", True)
    return SimpleNamespace(repo=repo, source_commit=head, q_python=sys.executable,
        runtime_config=config_path, deployment_config=deployment_path,
        game_plan=game_path, publication=tmp_path / "publication", evaluation_root=tmp_path / "evaluation",
        mapper=mapper_artifact.path, mapper_manifest_digest=mapper.artifact_digest,
        reference_tables_digest=reference_tables_digest(values()),
        smoke_v3=smoke_artifact.path, smoke_v3_manifest_digest=smoke_artifact.manifest_digest,
        q_checkout=tmp_path / "q-checkout", q_fit=tmp_path / "q-fit",
        work_directory=tmp_path / "work", destination=tmp_path / "destination")


def _smoke_reads(monkeypatch, root, worker_count):
    reads = []
    original = Path.read_bytes

    def read_bytes(path):
        if path.parent == root:
            reads.append((worker_count(), path.name))
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    return reads

@pytest.mark.parametrize("bad_source", [False, True])
def test_gameplay_smoke_gate_and_source_share_one_read(tmp_path, monkeypatch, bad_source):
    from scripts import collect_games, qwen3_gameplay_predictor
    from werewolf.interventions.online import preflight
    from werewolf.interventions import gameplay_server, offline

    args = _setup(tmp_path, monkeypatch)
    deployment = yaml.safe_load(args.deployment_config.read_bytes())
    provenance = json.loads(args.game_plan.read_bytes())["environment_provenance"]
    provenance.update(model_manifest_sha256="e" * 64, hf_revision="fixture", model_path=deployment["model"])
    collection_id = "gameplay-smoke-fixture"
    game_plan = construct_collection_plan(ordered_seed_pool=collect_games.derive_seed_pool(collection_id, 2),
        **plan_fields({"collection_id": collection_id, "target_games": 2, "seed_pool_size": 2,
                     "call_limit": 10000}, args.source_commit, provenance))
    excluded = [{"collection_id": name} for name in ("paper-phase2-online-terminal-pilot-v1",
        "paper-phase2-online-probe-pilot-v1", *(f"paper-phase2-online-probe-qualification-v{i}" for i in (1, 2, 3)))]
    tom_collection = "paper-tom-gameplay-ablation-v1"
    qualification_digest = "f" * 64
    bound = {**{key: getattr(args, key) for key in ("q_python", "mapper_manifest_digest",
            "reference_tables_digest", "smoke_v3_manifest_digest")},
        "qualified_runtime_manifest_digest": qualification_digest,
        "q_fit_digest": qwen3_gameplay_predictor.FIT_DIGEST, "q_seal_digest": qwen3_gameplay_predictor.SEAL_DIGEST,
        "runtime_config_sha256": provenance["runtime_config_sha256"],
        "deployment_config_sha256": provenance["serve_config_sha256"],
        "additional_seed_exclusions": {"tom_gameplay_seed_rule": f"{tom_collection}:100",
            "seeds": list(collect_games.derive_seed_pool(tom_collection, 100))},
        "paths": {key: str(getattr(args, key)) for key in ("runtime_config", "deployment_config", "publication",
            "evaluation_root", "mapper", "smoke_v3", "q_checkout", "q_fit")}}
    source = {"commit": args.source_commit}
    plan = {"purpose": "qualification", "runtime_inputs": bound, "source": source,
            "game_plan": game_plan.to_record(), "exclusions": excluded, "randomized_games": 2}
    monkeypatch.setattr(gameplay_server, "freeze_source", lambda _: source)
    monkeypatch.setattr(preflight, "qualification_inputs", lambda: (
        None, {**bound, "canonical_game_plan": excluded[0]}, SimpleNamespace(manifest_digest=qualification_digest)))
    monkeypatch.setattr(gameplay_server, "verify_q_static", lambda *_: None)
    monkeypatch.setattr(collect_games, "model_manifest",
                        lambda _: (provenance["model_manifest_sha256"], provenance["hf_revision"]))
    monkeypatch.setattr(offline, "build_development_layer", lambda *_: SimpleNamespace(values=values()))

    def no_startup(*args, **kwargs):
        pytest.fail("Smoke validation must precede Worker or service startup")

    monkeypatch.setattr(gameplay_server, "verify_runtime_service", no_startup)
    monkeypatch.setattr(qwen3_gameplay_predictor, "Qwen3GameplayPredictorClient", no_startup)
    smoke_reads = _smoke_reads(monkeypatch, args.smoke_v3, lambda: 0)
    if bad_source:
        source_file = args.repo / "werewolf/interventions/language/verified_speech.py"
        source_file.write_bytes(source_file.read_bytes() + b"\n# drift\n")
        monkeypatch.setattr(gameplay_server, "bind_campaign_profile", lambda *_args, **_kwargs: None)
        with pytest.raises(ValueError, match="Smoke-V3 source bytes differ"):
            gameplay_server.execute_server(plan, repo=args.repo, work=args.work_directory,
                                          destination=args.destination, allow_gpu=True)
    else:
        paths, _, _, mapper, _ = gameplay_server.server_inputs(plan, args.repo)
        assert paths["smoke_v3"] == args.smoke_v3
        assert mapper.artifact_digest == args.mapper_manifest_digest
    assert sorted(smoke_reads) == [(0, path.name) for path in sorted(args.smoke_v3.iterdir())]
    assert not args.work_directory.exists() and not args.destination.exists()
