"""合成 Seal 验证、严格联结和游戏级统计。"""

import json
import math
from pathlib import Path

import pytest
import torch

from tests.tom.test_final_lifecycle import independent_test_case
from tests.tom_llm.conftest import NativeReplies, Replies
from werewolf.artifact_io import sha256_bytes
from werewolf.tom import final_evaluation
from werewolf.tom.protocol import bootstrap_indices
from werewolf.tom_llm import reference, selection
from werewolf.tom_llm.baseline_analysis import analyze_runs
from werewolf.tom_llm.evaluation import compare
from werewolf.tom_llm.experiment import row_keys
from werewolf.tom_llm.live_runner import run_model
from werewolf.tom_llm.prompt import CONDITIONS


def test_report_checks_all_seals_before_supervision_and_publishes_game_macro(
        make_run, cloud_run, development, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from werewolf.tom import makto
    from werewolf.tom_llm import baseline_analysis, deployment, experiment, multimodel

    identity = final_evaluation.epoch35_model_identity()
    source = {**experiment.source_identity(), "source_revision": "9" * 40, "source_inventory_clean": True}
    for module in (baseline_analysis, experiment, multimodel):
        monkeypatch.setattr(module, "source_identity", lambda: source)
    monkeypatch.setattr(deployment, "baseline_root", lambda path: tmp_path)
    monkeypatch.setattr(baseline_analysis, "PRIMARY_COUNTS", (15, 15))

    class MockEpoch35(torch.nn.Module):
        graph = {"graph_digest": identity["graph_digest"]}
        temporal = SimpleNamespace(artifact_digest=identity["temporal_artifact_digest"], day=range(12))
        calls = 0

        def forward(self, **_batch):
            self.calls += 1
            probs = torch.ones((1, 7, 7))
            probs[0].fill_diagonal_(0.)
            probs[0, 0, 2] = 2.
            return (probs / probs.sum(-1, keepdim=True)).log()

    # 共用项目真实 Plan tensorization，权重加载使用隔离替身。
    from werewolf.tom.dataset import ExperimentCapacity
    model = MockEpoch35().eval()
    model.capacity = ExperimentCapacity(1024)
    def load(checkpoint, temporal):
        assert checkpoint == development.kwargs["checkpoint"] and temporal == "frozen-temporal"
        return model
    monkeypatch.setattr(makto, "load_epoch35_model", load)
    sealed = {}
    for name in CONDITIONS:
        run = make_run(condition=name)
        replies = Replies("bad json" if name == "structured-non-thinking" else None,
                          value=0 if name == "raw-thinking" else 1)
        seal = run_model(run, replies)
        sealed[run.root] = seal.manifest_digest
    smoke = make_run(condition="raw-thinking", smoke=True)
    smoke_seal = run_model(smoke, Replies())
    assert smoke_seal.manifest["scope"] == "smoke" and len(smoke.tasks) == 3

    original = Path.open
    gold = []
    def track_open(path, *args, **kw):
        if path.name in {"belief_observations.jsonl", "private_replay_evidence.json"}:
            gold.append(path)
            assert path.parents[1].name in run.record["selection"]["game_bundles"]
        return original(path, *args, **kw)
    monkeypatch.setattr(Path, "open", track_open)
    destination = tmp_path / "analysis"
    epoch = reference.predict_development_reference(
        **development.kwargs, temporal="frozen-temporal", destination=tmp_path / "epoch35")
    assert not gold and model.calls == 3
    assert epoch.manifest["coverage"]["public_prediction_row_count"] == 21
    assert epoch.manifest["coverage"]["public_alive_row_count"] == len(run.tasks)
    kwargs = {**development.kwargs, "reference_path": epoch.path, "reference_digest": epoch.manifest_digest}
    bad = {**sealed, run.root: "0" * 64}
    with pytest.raises(ValueError, match="seal identity"):
        analyze_runs(bad, destination, **kwargs)
    with pytest.raises(ValueError, match="Epoch 35 Development Seal mismatch"):
        analyze_runs(sealed, destination, **{**kwargs, "reference_digest": "0" * 64})
    mixed = {root: value for root, value in sealed.items() if root.name != "raw-thinking"}
    with pytest.raises(ValueError, match="smoke"):
        analyze_runs({**mixed, smoke.root: smoke_seal.manifest_digest}, destination, **kwargs)
    from tests.development_publication.test_development_publication import _republish
    for field in ("temporal_artifact_digest", "checkpoint_digest", "selection"):
        drift = _republish(epoch.path, tmp_path / field, manifest_updates={field: None})
        with pytest.raises(ValueError, match="model/Selection/Source"):
            analyze_runs(sealed, destination, **{**kwargs, "reference_path": drift.path,
                                                "reference_digest": drift.manifest_digest})
    rows = (epoch.path / "predictions.jsonl").read_bytes().splitlines()
    first = json.loads(rows[0])
    first["plan_digest"] = "0"*64
    from werewolf.artifact_io import canonical_jsonl_bytes
    drift = _republish(epoch.path, tmp_path / "plan", files={
        "predictions.jsonl": canonical_jsonl_bytes([first, *map(json.loads, rows[1:])])})
    with pytest.raises(ValueError, match="misaligned"):
        analyze_runs(sealed, destination, **{**kwargs, "reference_path": drift.path,
                                            "reference_digest": drift.manifest_digest})
    assert not gold and not destination.exists()

    artifact = analyze_runs(sealed, destination, **kwargs)
    report = json.loads((artifact.path / "analysis.json").read_bytes())
    assert len(gold) == 6 and report["mode"] == "mock" and report["epoch35_unmixed"] is not None
    assert report["coverage"]["public_requests_per_condition"] == len(run.tasks)
    assert report["coverage"]["primary"] == report["system"]["row_count"] > 0
    assert report["coverage"]["games"] == 3 and len(report["system"]["paired_left_minus_right"]) == 9
    assert set(report["system"]["cells"]) == {*CONDITIONS, "epoch35", "uniform"}
    assert report["diagnostics"]["structured-non-thinking"]["public"]["invalid"] == len(run.tasks)
    assert report["system"]["cells"]["structured-non-thinking"]["kl"] == report["system"]["cells"]["uniform"]["kl"]
    assert report["legal_only"]["raw-thinking"]["row_count"] == report["coverage"]["primary"]
    assert report["positive_sum_only"]["raw-thinking"]["row_count"] == report["common_legal"]["row_count"] == 0
    assert report["diagnostics"]["raw-thinking"]["nu"]["all_zero_rate"] == 1
    delta = report["system"]["paired_left_minus_right"]["raw-thinking - epoch35"]
    assert len(delta["by_game"]["kl"]) == 3
    assert report["bootstrap"]["replicates"] == 10000
    with pytest.raises(ValueError, match="new destination"):
        analyze_runs(sealed, destination, **kwargs)

    cloud = cloud_run("gemini", smoke=False, request_limit=len(run.tasks))
    cloud_seal = run_model(cloud, NativeReplies(cloud, ("positive",)))
    extra_local = make_run(condition="glm4-raw")
    extra_seal = run_model(extra_local, Replies())
    mixed = {**sealed, cloud.root: cloud_seal.manifest_digest, extra_local.root: extra_seal.manifest_digest}
    declared = {**dict.fromkeys((*CONDITIONS, "glm4-raw")), cloud.key: cloud.spec}
    with pytest.raises(ValueError, match="report model identity drift"):
        analyze_runs(mixed, tmp_path / "mixed", expected_runs={**declared, cloud.key: None}, **kwargs)
    assert len(gold) == 6
    result = analyze_runs(mixed, tmp_path / "mixed", expected_runs=declared, **kwargs)
    mixed_report = json.loads((result.path / "analysis.json").read_bytes())
    assert mixed_report["coverage"] == report["coverage"]
    assert set(mixed_report["system"]["cells"]) == {*report["system"]["cells"], cloud.key, "glm4-raw"}
    assert mixed_report["model_specs"][cloud.key]["spec"]["provider"] == "gemini"
    assert mixed_report["efficiency"][cloud.key]["cached_input_tokens"]["sum"] == len(run.tasks) * 15

    from werewolf.tom_llm.prompt import SET_PROTOCOL
    from werewolf.tom_llm.task import ORIGINAL_SET_REPORT

    set_seals = {}
    # 复用合成公开输入和同一个 Epoch 35 参考。
    for name in ORIGINAL_SET_REPORT:
        item = experiment.prepare_run(tmp_path / "set" / name, run_id=name, protocol=SET_PROTOCOL,
                                      count_tokens=lambda _: 100, **development.kwargs)
        set_seals[item.root] = run_model(item, Replies()).manifest_digest
    declared_set = dict.fromkeys(ORIGINAL_SET_REPORT)
    wrong = {path: value for path, value in set_seals.items() if path.name != "raw-non-thinking"}
    wrong.update({path: value for path, value in sealed.items() if path.name == "raw-non-thinking"})
    with pytest.raises(ValueError, match="unsupported schema_version"):
        analyze_runs(wrong, tmp_path / "wrong-protocol", expected_runs=declared_set, protocol=SET_PROTOCOL, **kwargs)
    result = analyze_runs(set_seals, tmp_path / "set-analysis", expected_runs=declared_set,
                          protocol=SET_PROTOCOL, **kwargs)
    set_report = json.loads((result.path / "analysis.json").read_bytes())
    assert result.manifest["schema_version"] == SET_PROTOCOL
    assert set(set_report["system"]["cells"]) == {*ORIGINAL_SET_REPORT, "epoch35", "uniform"}
    assert set_report["common_legal"]["row_count"] == set_report["coverage"]["primary"]
    assert set_report["diagnostics"]["raw-non-thinking"]["public"]["empty_set_rate"] == 1

    from werewolf.tom_llm.task import SET_REPORT_METHODS
    from werewolf.tom_llm import physical
    old_source = {**source, "source_revision": multimodel.SET_HISTORICAL_REVISION}
    registry = {}
    runtime = {"argv_options": {"model": "/model"}, "environment_prefix": "/env", "gpu_uuid": "GPU-fixed"}
    monkeypatch.setattr(physical, "verify_model", lambda *_: {"pinned": True})
    monkeypatch.setattr(deployment, "profile", lambda *_a, **_kw: runtime)
    monkeypatch.setattr(experiment, "check_cpu_parity", lambda tasks, *_: [(100, "1" * 64)] * len(tasks))
    monkeypatch.setattr(baseline_analysis, "HISTORICAL_SET_ROOT", tmp_path / "original")
    monkeypatch.setattr(baseline_analysis, "HISTORICAL_SET_SEALS", registry)
    monkeypatch.setattr(baseline_analysis, "audit_set_compatibility", lambda _: (old_source, {"registry": ["old", "new"]}))
    expanded = {}
    for name in SET_REPORT_METHODS:
        historic = name not in ("gemma4-raw", "hunyuan7b-raw")
        run_source = old_source if historic else source
        monkeypatch.setattr(experiment, "source_identity", lambda: run_source)
        monkeypatch.setattr("werewolf.tom_llm.live_runner.source_identity", lambda: run_source)
        root = tmp_path / ("original" if historic else "expansion") / name
        item = experiment.prepare_run(root, run_id=name, protocol=SET_PROTOCOL, runtime=runtime,
                                      **development.kwargs)
        seal = run_model(item, Replies())
        expanded[root] = seal.manifest_digest
        if historic:
            registry[name] = seal.manifest_digest

    expanded_kwargs = {**kwargs, "expected_runs": dict.fromkeys(SET_REPORT_METHODS), "protocol": SET_PROTOCOL}
    first, *other = expanded
    with pytest.raises(ValueError, match="complete declared"):
        analyze_runs({p: expanded[p] for p in other}, tmp_path / "short", **expanded_kwargs)
    with pytest.raises(ValueError, match="unapproved historical Set Seal"):
        analyze_runs({**expanded, first: "0" * 64}, tmp_path / "unapproved", **expanded_kwargs)
    monkeypatch.setattr(baseline_analysis, "audit_set_compatibility", lambda _: (source, {}))
    with pytest.raises(ValueError, match="historical Set Source"):
        analyze_runs(expanded, tmp_path / "wrong-source", **expanded_kwargs)
    monkeypatch.setattr(baseline_analysis, "audit_set_compatibility", lambda _: (old_source, {"registry": ["old", "new"]}))
    historical_ref = _republish(epoch.path, tmp_path / "historical-ref", manifest_updates={"source": old_source})
    result = analyze_runs(expanded, tmp_path / "expansion-report", **{
        **expanded_kwargs, "reference_path": historical_ref.path, "reference_digest": historical_ref.manifest_digest})
    report = json.loads((result.path / "analysis.json").read_bytes())
    assert set(report["system"]["cells"]) == {*SET_REPORT_METHODS, "epoch35", "uniform"}
    assert report["source"] == source and report["source_compatibility"]["epoch35_source"] == old_source
    assert report["source_compatibility"]["prediction_sources"]["glm4-raw"] == old_source
    assert report["source_compatibility"]["prediction_sources"]["gemma4-raw"] == source
    assert report["excluded_methods"]["yi-raw"] == "smoke_length_4_of_4"

    prior_source = {**source, "source_revision": multimodel.SET_EXPANSION_REVISION}
    prior = _republish(epoch.path, tmp_path / "expansion-ref", manifest_updates={"source": prior_source})
    prior_kwargs = {**expanded_kwargs, "reference_path": prior.path, "reference_digest": prior.manifest_digest}
    with pytest.raises(ValueError, match="unapproved expansion Epoch 35 Seal"):
        analyze_runs(expanded, tmp_path / "unapproved-expansion", **prior_kwargs)
    monkeypatch.setattr(reference, "SET_EXPANSION_EPOCH35_SEAL", prior.manifest_digest)
    monkeypatch.setattr(multimodel, "audit_set_epoch35_source", lambda _: {**prior_source, "commit_tree": "wrong"})
    with pytest.raises(ValueError, match="Epoch 35 Development model/Selection/Source mismatch"):
        analyze_runs(expanded, tmp_path / "altered-expansion-source", **prior_kwargs)
    monkeypatch.setattr(multimodel, "audit_set_epoch35_source", lambda _: prior_source)
    preserved = analyze_runs(expanded, tmp_path / "preserved-epoch35", **prior_kwargs)
    preserved_report = json.loads((preserved.path / "analysis.json").read_bytes())
    assert preserved_report["source_compatibility"]["epoch35_source"] == prior_source
    assert preserved_report["system"] == report["system"]


def test_set_source_audit_checks_attestation_git_inventory_and_frozen_science(tmp_path, monkeypatch):
    import subprocess
    from werewolf.tom_llm import multimodel

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args])

    monkeypatch.setattr(multimodel, "_git", git)
    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Test")
    base = tmp_path / "werewolf/tom_llm"
    base.mkdir(parents=True)
    (tmp_path / "configs/paper").mkdir(parents=True)
    (tmp_path / "configs/paper/tom-llm-models-v1.json").write_text("{}")
    (tmp_path / "setup.py").write_text("# package\n")
    audited, frozen = base / "model_spec.py", base / "prompt.py"
    audited.write_text("# old models\n")
    frozen.write_text("# frozen prompt\n")

    def commit(message):
        git("add", "--", "werewolf", "configs", "setup.py")
        git("commit", "-qm", message)
        return multimodel.committed_source(git("rev-parse", "HEAD").decode().strip())

    old = commit("frozen")
    monkeypatch.setattr(multimodel, "SET_HISTORICAL_REVISION", old["source_revision"])
    audited.write_text("# new models only\n")
    unsigned = commit("unsigned")
    with pytest.raises(ValueError, match="lacks the Set audit"):
        multimodel.audit_set_compatibility(unsigned)
    def attested(source):
        git("commit", "--allow-empty", "-qm",
            "audited\n\nTomBaseline-Set-Compatibility: " + source["implementation_digest"])
        return multimodel.committed_source(git("rev-parse", "HEAD").decode().strip())
    accepted = attested(unsigned)
    historical, changes = multimodel.audit_set_compatibility(accepted)
    assert historical == old and set(changes) == {"werewolf/tom_llm/model_spec.py"}
    with pytest.raises(ValueError, match="does not match its Git commit"):
        multimodel.audit_set_compatibility({**accepted, "commit_tree": old["commit_tree"]})
    monkeypatch.setattr(multimodel, "SET_EXPANSION_REVISION", accepted["source_revision"])
    (base / "deployment.py").write_text("# Gemma deployment fix\n")
    repaired = attested(commit("repair Gemma"))
    assert multimodel.audit_set_epoch35_source(repaired) == accepted
    with pytest.raises(ValueError, match="not an ancestor"):
        multimodel.audit_set_epoch35_source(old)
    frozen.write_text("# altered science\n")
    altered = attested(commit("changes prompt"))
    with pytest.raises(ValueError, match="unaudited scientific"):
        multimodel.audit_set_compatibility(altered)
    with pytest.raises(ValueError, match="unaudited Epoch 35"):
        multimodel.audit_set_epoch35_source(altered)


def test_shared_test_seal_check_and_selected_legal_population(independent_test_case, monkeypatch):
    case = independent_test_case
    predictions = case.root / "predictions"
    seal = final_evaluation.predict_independent_test(case.split.artifact.path, case.collection,
                                                      "checkpoint", "temporal", predictions)
    monkeypatch.setattr(selection, "TEST_SPLIT_DIGEST", case.split.digest)
    monkeypatch.setattr(selection, "TEST_SIZE", 2)
    monkeypatch.setattr(selection, "TEST_COUNT", 1)
    _, chosen = selection.open_selection(case.split.artifact.path, scope="independent_test")
    _, _, _, inputs, _ = final_evaluation.open_independent_test_predictions(
        case.split.artifact.path, case.collection, predictions, seal.manifest_digest)
    keys = row_keys([r for _, _, rows in inputs for r in rows if r["observer_alive"]
                     and r["game_id"] in chosen["game_bundles"]])

    reads = []
    original = final_evaluation.read_bundle_supervision
    def read(bundle, prefixes):
        reads.append(bundle.manifest["game_id"])
        return original(bundle, prefixes)
    monkeypatch.setattr(final_evaluation, "read_bundle_supervision", read)
    def load(selected, public_keys):
        return reference.open_reference(case.split.artifact.path, case.collection, predictions, selected,
                                        public_keys=public_keys)

    with pytest.raises(ValueError, match="Seal mismatch"):
        load(chosen, keys)
    monkeypatch.setattr(reference, "PREDICTION_SEAL", seal.manifest_digest)
    monkeypatch.setattr(reference, "TEST_PREDICTION_SOURCE", case.source["source_revision"])
    with pytest.raises(ValueError, match="Selection mismatch"):
        load({**chosen, "seed": 1729}, keys)
    with pytest.raises(ValueError, match="do not align"):
        load(chosen, keys[:-1])
    assert not reads
    identity, primary, population = load(chosen, keys)
    assert reads == list(chosen["game_bundles"])
    assert identity["seal_digest"] == seal.manifest_digest
    assert {r["game_id"] for r in primary} == set(reads)
    assert any(not row["nu"] for row in population)
    report = compare(primary, {}, reads, epoch35=True)
    assert {"epoch35", "uniform"} == set(report["system"]["cells"])
    assert report["epoch35_unmixed"]["row_count"] == len(primary)
    assert {r["probability"][r["observer"]] for r in primary} == {0.}


def test_game_macro_uniform_fallback_and_paired_nu_are_population_exact():
    keys = [{"game_id": g, "boundary_id": b, "observer": 0, "prefix_digest": "a"*64, "plan_digest": "b"*64}
            for g, b in [("a", "1"), ("a", "2"), ("b", "1")]]
    gold = [{**key, "q": [0, 1, 0, 0, 0, 0, 0] if key["game_id"] == "a" else [0]+[1/6]*6}
            for key in keys]
    valid = {"status": "valid_positive_sum", "failure_type": None, "raw_values": ["1", "0", "0", "0", "0", "0"],
             "probability": [0, 1, 0, 0, 0, 0, 0]}
    invalid = {"status": "invalid", "failure_type": "invalid_json", "raw_values": None, "probability": None}
    a = [{**key, "prediction": p} for key, p in zip(keys, [valid, invalid, valid], strict=True)]
    b = [{**key, "prediction": valid} for key in keys]
    result = compare(gold, {"A": a, "B": b}, ["b", "a"])
    system = result["system"]
    assert system["cells"]["uniform"]["kl"]["point"] == pytest.approx(math.log(6) / 2, abs=1e-6)
    assert system["bootstrap_indices_sha256"] == sha256_bytes(bootstrap_indices(["a", "b"], 10000, 1729).tobytes())
    assert system["cells"]["A"]["row_count"] == 3
    assert system["cells"]["A"]["nu_row_count"] == 2 and system["nu_games"] == ["a"]
    assert result["common_legal"]["row_count"] == 2
    assert system["paired_left_minus_right"]["A - B"]["kl"]["point"] > 0
    assert result["diagnostics"]["A"]["primary"]["positive_sum_raw_zero_rows"] == 2
    with pytest.raises(ValueError, match="coverage"):
        compare(gold, {"A": a[1:]}, ["a", "b"])
    with pytest.raises(ValueError, match="coverage"):
        compare(gold, {"A": [*a, a[0]]}, ["a", "b"])


def test_independent_set_report_requires_six_aligned_seals_before_supervision(
        independent_test_case, make_run, tmp_path, monkeypatch):
    import shutil

    from tests.development_publication.test_development_publication import _republish
    from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes
    from werewolf.tom_llm import baseline_analysis, deployment, experiment, live_runner, operations, physical
    from werewolf.tom_llm.common import digest
    from werewolf.tom_llm.evaluation import TEST_EVALUATION_DIGEST
    from werewolf.tom_llm.model_spec import LOCAL_MODELS, ModelSpec
    from werewolf.tom_llm.prompt import SET_PROTOCOL
    from werewolf.tom_llm.task import SET_REPORT_METHODS, public_tasks

    case = independent_test_case
    source = {**case.source, "source_inventory_clean": True}
    for module in (baseline_analysis, experiment, live_runner):
        monkeypatch.setattr(module, "source_identity", lambda: source)
    monkeypatch.setattr(deployment, "baseline_root", lambda _: tmp_path)
    old = make_run(protocol=SET_PROTOCOL)
    old_seal = run_model(old, Replies())

    split_path = case.split.artifact.path
    epoch = final_evaluation.predict_independent_test(split_path, case.collection, "checkpoint", "temporal",
                                                      tmp_path / "test-reference")
    monkeypatch.setattr(selection, "TEST_SPLIT_DIGEST", case.split.digest)
    monkeypatch.setattr(selection, "TEST_SIZE", 2)
    monkeypatch.setattr(selection, "TEST_COUNT", 2)
    split, frozen = selection.open_selection(split_path, scope=experiment.TEST_SCOPE)
    tasks = [task for _, pres in experiment.public_games(split, case.collection, frozen)
             for task in public_tasks(pres, condition="raw-non-thinking", protocol=SET_PROTOCOL)]
    keys = row_keys(tasks)
    monkeypatch.setattr(experiment, "TEST_SELECTION_DIGEST", digest(frozen))
    monkeypatch.setattr(experiment, "TEST_PUBLIC_ROWS_DIGEST", digest(keys))
    monkeypatch.setattr(experiment, "TEST_PUBLIC_COUNTS", (2, 2, len(keys)))
    monkeypatch.setattr(reference, "PREDICTION_SEAL", epoch.manifest_digest)
    monkeypatch.setattr(reference, "TEST_PREDICTION_SOURCE", case.source["source_revision"])
    monkeypatch.setattr(physical, "verify_model", lambda spec, _: {"model": spec.key})
    monkeypatch.setattr(experiment, "check_cpu_parity", lambda tasks, *_: [(100, "1"*64)] * len(tasks))
    monkeypatch.setattr(experiment, "TEST_MODEL_BINDINGS", {
        name: (ModelSpec(LOCAL_MODELS[name]).digest, digest({"model": LOCAL_MODELS[name]}))
        for name in SET_REPORT_METHODS})

    opened = []
    original = Path.open
    def checked(path, *args, **kwargs):
        if path.name in {"belief_observations.jsonl", "private_replay_evidence.json"}:
            opened.append(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", checked)

    prepared, seals = {}, {}
    runtime = {"argv_options": {"model": "/models/mock"}, "gpu_uuid": experiment.TEST_GPU,
               "environment_prefix": experiment.TEST_ENV}
    args = {"split_path": split_path, "collection": case.collection, "checkpoint": tmp_path / "checkpoint",
            "scope": experiment.TEST_SCOPE, "protocol": SET_PROTOCOL}
    for name in SET_REPORT_METHODS:
        run = experiment.prepare_run(tmp_path / "test-runs" / name, run_id=name, runtime=runtime, **args)
        prepared[name] = experiment.open_run(run.root, protocol=SET_PROTOCOL, check_source=True)
        assert run.record["evaluation_protocol_digest"] == TEST_EVALUATION_DIGEST
        if name == SET_REPORT_METHODS[0]:
            def interrupted(_):
                raise RuntimeError("interrupted after receipt")
            with pytest.raises(RuntimeError, match="interrupted"):
                run_model(run, Replies(), after_received=interrupted)
            resumed = Replies()
            sealed = run_model(run, resumed, resume=True)
            assert len(resumed.calls) == len(keys) - 1
        else:
            sealed = run_model(run, Replies())
        assert sealed.manifest["scope"] == experiment.TEST_SCOPE
        seals[run.root] = sealed.manifest_digest

    first = prepared[SET_REPORT_METHODS[0]]
    others = {p: d for p, d in seals.items() if p != first.root}
    cfg = {"output_root": str(first.root.parent), "protocol": SET_PROTOCOL,
           "model_directory": "/models/mock", "scope": "development"}
    with pytest.raises(ValueError, match="scope differs"):
        operations.configured_run(cfg, first.record["run_id"], with_tasks=False)
    cfg["scope"] = experiment.TEST_SCOPE
    assert operations.configured_run(cfg, first.record["run_id"], with_tasks=False).record == first.record

    destination = first.root.parent / "analysis"
    kwargs = {**args, "reference_path": epoch.path, "reference_digest": epoch.manifest_digest,
              "expected_runs": dict.fromkeys(SET_REPORT_METHODS)}

    def rejected(submitted, reason, **changes):
        with pytest.raises(ValueError, match=reason):
            analyze_runs(submitted, destination, **{**kwargs, **changes})
        assert not opened and not destination.exists()

    rejected(others, "complete declared")
    rejected(seals, "six-model list", expected_runs=dict.fromkeys(SET_REPORT_METHODS[:-1]))
    rejected({**others, first.root: "0"*64}, "seal identity")
    rejected({**others, old.root: old_seal.manifest_digest}, "Run scope")
    rejected(seals, "Reference Seal mismatch", reference_digest="0"*64)

    for field, value, reason in (
        ("selection", {**frozen, "seed": 0}, "Selection"),
        ("model_spec_digest", "0"*64, "ModelSpec drift"),
        ("evaluation_protocol_digest", "0"*64, "evaluation protocol"),
        ("wire_digest", "0"*64, "Wire drift"),
    ):
        root = tmp_path / field / first.root.name
        record = {**first.record, field: value}
        _republish(first.artifact.path, root / "contract", files={
            "record.json": canonical_json_bytes(record), "requests.jsonl": canonical_jsonl_bytes(first.tasks),
        }, manifest_updates={"record_digest": digest(record)})
        rejected({**others, root: seals[first.root]}, reason)

    root = tmp_path / "incomplete" / first.root.name
    shutil.copytree(first.root / "contract", root / "contract")
    shutil.copyfile(first.root / "requests.jsonl", root / "requests.jsonl")
    rows = [json.loads(line) for line in (first.root / "seal/predictions.jsonl").read_bytes().splitlines()][:-1]
    broken = _republish(first.root / "seal", root / "seal", files={
        "predictions.jsonl": canonical_jsonl_bytes(rows)}, manifest_updates={"rows_digest": digest(rows)})
    rejected({**others, root: broken.manifest_digest}, "coverage drift")

    result = analyze_runs(seals, destination, **kwargs)
    r = json.loads((result.path / "analysis.json").read_bytes())
    assert result.manifest["scope"] == experiment.TEST_SCOPE
    assert set(result.manifest["file_table"]) == {"analysis.json", "metrics.csv", "paired.csv",
                                                   "per-game.csv", "population.csv"}
    assert r["test_identity"]["evaluation_protocol_digest"] == TEST_EVALUATION_DIGEST
    assert len(opened) == 4 and {p.parents[1].name for p in opened} == set(case.games)
    assert r["coverage"]["primary"] == sum(g["primary"] for g in r["coverage"]["per_game"].values())
    assert 0 < r["coverage"]["nu"] < r["coverage"]["primary"]
    assert len(r["system"]["games"]) == 2 and len(r["system"]["nu_games"]) == 1
    assert r["supplement"]["r1"]["sensitivity"]["1e-06"]["kl"]["metrics"]["uniform"] == r["system"]["cells"]["uniform"]["kl"]
    assert r["supplement"]["r3"]["by_epsilon"]["0.0"]["pairs"]["epoch35"]["uniform"]["wins"] in (0, 1, 2)

    from werewolf.tom_llm.evaluation import DISTRIBUTION_EVALUATION_DIGEST
    from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL

    opened.clear()
    monkeypatch.setattr(baseline_analysis, "SET_TEST_ROOT", first.root.parent)
    monkeypatch.setattr(baseline_analysis, "SET_TEST_ANALYSIS", result.manifest_digest)
    monkeypatch.setattr(baseline_analysis, "audit_set_test_source", lambda _: (source, {}))
    dist_source = {**source, "source_revision": "d"*40}
    for module in (baseline_analysis, experiment, live_runner):
        monkeypatch.setattr(module, "source_identity", lambda: dist_source)

    dist_args = {**args, "protocol": DISTRIBUTION_PROTOCOL}
    distributed = {}
    for name in SET_REPORT_METHODS:
        run = experiment.prepare_run(tmp_path / "distribution" / name, run_id=name, runtime=runtime, **dist_args)
        reopened = experiment.open_run(run.root, protocol=DISTRIBUTION_PROTOCOL)
        assert row_keys(reopened.tasks) == keys
        assert reopened.record["evaluation_protocol_digest"] == DISTRIBUTION_EVALUATION_DIGEST
        distributed[run.root] = run_model(run, Replies()).manifest_digest

    dist_kwargs = {**kwargs, "protocol": DISTRIBUTION_PROTOCOL}
    destination = tmp_path / "distribution" / "analysis"
    with pytest.raises(ValueError, match="schema_version"):
        analyze_runs({**dict(list(distributed.items())[1:]), first.root: seals[first.root]}, destination, **dist_kwargs)
    with pytest.raises(ValueError, match="complete declared"):
        analyze_runs(dict(list(distributed.items())[1:]), destination, **dist_kwargs)
    monkeypatch.setattr(baseline_analysis, "SET_TEST_ANALYSIS", "0"*64)
    with pytest.raises(ValueError, match="frozen Set Test Analysis"):
        analyze_runs(distributed, destination, **dist_kwargs)
    assert not opened and not destination.exists()
    monkeypatch.setattr(baseline_analysis, "SET_TEST_ANALYSIS", result.manifest_digest)

    def public_first(path, *args, **kwargs):
        assert path != result.path / "analysis.json", "Set scoring payload must never be consulted"
        return checked(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", public_first)
    output = analyze_runs(distributed, destination, **dist_kwargs)
    joined = json.loads((output.path / "analysis.json").read_bytes())
    assert len(opened) == 4 and len(joined["system"]["cells"]) == 14
    assert joined["coverage"] == r["coverage"]
    assert joined["set_prediction_seals"] == result.manifest["prediction_seals"]
    assert joined["test_identity"]["set_analysis_seal"] == result.manifest_digest
    for name in SET_REPORT_METHODS:
        assert joined["system"]["cells"][name] == r["system"]["cells"][name]
        method = f"distribution/{name}"
        assert joined["diagnostics"][method]["public"]["positive_sum"] == len(keys)
        same_model = joined["supplement"]["r3"]["by_epsilon"]["0.0"]["pairs"][name][method]
        assert (same_model["wins"], same_model["ties"], same_model["losses"]) == (0, 2, 0)

    from tests.tom_llm.test_deepseek_responses import MockResponses, RUN_IDS, responses_spec
    from werewolf.tom_llm import responses_recovery

    monkeypatch.setattr(baseline_analysis, "DISTRIBUTION_TEST_ROOT", destination.parent)
    monkeypatch.setattr(baseline_analysis, "DISTRIBUTION_TEST_ANALYSIS", output.manifest_digest)
    prior_sources = {
        "9c25b1d71267a00ca2e4d30419706ccdca04246a": source,
        "dbc447d9651099b09a94ac00fd743e3cb34115ff": dist_source,
    }
    monkeypatch.setattr(baseline_analysis, "committed_source", prior_sources.__getitem__)
    monkeypatch.setattr(experiment, "TEST_PROMPT_TASK_DIGESTS", {
        SET_PROTOCOL: digest(prepared["raw-non-thinking"].record["task_digests"]),
        DISTRIBUTION_PROTOCOL: digest(experiment.open_run(destination.parent / "raw-non-thinking",
                                                          protocol=DISTRIBUTION_PROTOCOL).record["task_digests"]),
    })
    flash_source = {**source, "source_revision": "e"*40}
    for module in (baseline_analysis, experiment, live_runner):
        monkeypatch.setattr(module, "source_identity", lambda: flash_source)

    specs = {name: responses_spec(name) for name in RUN_IDS}
    flash = {}
    resume_source = {**flash_source, "source_revision": "c" * 40}
    prior_sources.update({s["source_revision"]: s for s in (flash_source, resume_source)})
    for name, spec in specs.items():
        run = experiment.prepare_run(tmp_path / "flash" / name, run_id=name, cloud_spec=spec,
                                     request_limit=len(keys), physical_attempt_limit=len(keys) + 1,
                                     **{**args, "protocol": spec.protocol})
        class Interrupted(MockResponses):
            def send(self, wire, request_id):
                if self.calls:
                    raise live_runner.OutcomeUnknown("response lost")
                return super().send(wire, request_id)

        with pytest.raises(live_runner.OutcomeUnknown):
            run_model(run, Interrupted())
        from werewolf.tom_llm import multimodel

        monkeypatch.setattr(multimodel, "source_identity", lambda: resume_source)
        monkeypatch.setattr(live_runner, "source_identity", lambda: resume_source)
        monkeypatch.setattr(responses_recovery, "check_dispatch_window", lambda _: None)
        binding = responses_recovery.replacement_binding(live_runner.Journal(run))
        root = tmp_path / "flash-resumed" / name
        authority = responses_recovery.prepare_replacement(
            run.root, root, protocol=spec.protocol,
            **{key: binding[key] for key in ("unknown_event", "task_id", "wire_digest")},
            researcher_reference="offline test", dispatch_start="2026-12-11T18:00:00+08:00",
            dispatch_end="2026-12-14T09:00:00+08:00")
        continuation = experiment.open_run(root, protocol=spec.protocol)
        flash[root] = run_model(continuation, MockResponses(), resume=True, before_dispatch=lambda: None,
                                replacement_digest=authority.manifest_digest).manifest_digest
    monkeypatch.setattr(live_runner, "source_identity", lambda: flash_source)

    historical_paths = (result.path, output.path, *seals, *distributed)

    def snapshot():
        def hash_file(path):
            with original(path, "rb") as stream:
                return sha256_bytes(stream.read())
        return {p: hash_file(p) for root in historical_paths for p in root.rglob("*") if p.is_file()}

    originals = snapshot()
    opened.clear()
    flash_kwargs = {k: kwargs[k] for k in ("split_path", "collection", "reference_path", "reference_digest")}
    flash_destination = tmp_path / "flash" / "analysis"
    with pytest.raises(ValueError, match="separate|independent destination"):
        baseline_analysis.analyze_deepseek_runs(flash, output.path.parent / "new-analysis",
                                              expected_runs=specs, **flash_kwargs)
    with pytest.raises(ValueError, match="source|contract identity"):
        monkeypatch.setattr(baseline_analysis, "committed_source", lambda _: flash_source)
        baseline_analysis.analyze_deepseek_runs(flash, flash_destination, expected_runs=specs, **flash_kwargs)
    monkeypatch.setattr(baseline_analysis, "committed_source", prior_sources.__getitem__)
    with pytest.raises(ValueError, match="prediction seal identity"):
        first_flash = next(iter(flash))
        baseline_analysis.analyze_deepseek_runs({**flash, first_flash: "0"*64}, flash_destination,
                                              expected_runs=specs, **flash_kwargs)
    assert not opened and not flash_destination.exists()

    combined = baseline_analysis.analyze_deepseek_runs(flash, flash_destination, expected_runs=specs, **flash_kwargs)
    scored = json.loads((combined.path / "analysis.json").read_bytes())
    assert set(scored["system"]["cells"]) == set(joined["system"]["cells"]) | set(RUN_IDS)
    assert len(scored["prediction_seals"]) == 14
    assert all(scored["prediction_sources"][name] == flash_source
               and scored["prediction_continuation_sources"][name]["resume_source"] == resume_source
               for name in RUN_IDS)
    assert scored["coverage"] == joined["coverage"]
    assert scored["historical_analysis_seals"] == {SET_PROTOCOL: result.manifest_digest,
                                                   DISTRIBUTION_PROTOCOL: output.manifest_digest}
    assert all(scored["system"]["cells"][name] == cell for name, cell in joined["system"]["cells"].items())
    assert len(opened) == 4 and snapshot() == originals
    assert "deepseek-flash-distribution-nt - deepseek-flash-set-nt" in scored["system"]["paired_left_minus_right"]
    assert combined.manifest["primary_identity_digest"] == output.manifest["primary_identity_digest"]

    from werewolf.tom_llm.model_spec import execution_settings, input_limit
    from werewolf.tom_llm.task import THINKING_PAIRS

    class ThinkingReplies(Replies):
        def send(self, request, task_id):
            raw = json.loads(super().send(request, task_id))
            assert request["extra_body"]["include_reasoning"]
            assert request["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
            assert request["extra_body"]["return_token_ids"] is True
            raw["choices"][0]["message"]["reasoning"] = "不是应评分的 JSON"
            if len(self.calls) == 1:
                raw["usage"]["completion_tokens_details"] = {"reasoning_tokens": 4, "answer_tokens": 6}
            return json.dumps(raw)

    all_thinking = {}
    for protocol, historical, method_prefix in ((SET_PROTOCOL, seals, ""),
                                                 (DISTRIBUTION_PROTOCOL, distributed, "distribution/")):
        opened.clear()
        thinking = {}
        for on, off in THINKING_PAIRS.items():
            run = experiment.prepare_run(tmp_path / "thinking" / protocol / on, run_id=on,
                                         runtime=runtime, **{**args, "protocol": protocol})
            off_root = next(root for root in historical if root.name == off)
            old_run = experiment.open_run(off_root, protocol=protocol)
            assert experiment.open_run(run.root, protocol=protocol, check_source=True).tasks == run.tasks
            assert [{**task, "condition": off} for task in run.tasks] == old_run.tasks
            assert run.record["model_evidence"] == old_run.record["model_evidence"]
            active = run.record["execution"]
            assert input_limit(active) == (6144 if on == "gemma4-raw-thinking" else 7168)
            assert active["reasoning_parser"] == ("gemma4" if on == "gemma4-raw-thinking" else "qwen3")
            assert active["thinking_token_budget"] == (None if on == "gemma4-raw-thinking" else 512)
            disabled = execution_settings(run.spec, off)
            assert not disabled["include_reasoning"]
            assert {**active["decoding"], "max_tokens": disabled["decoding"]["max_tokens"]} == disabled["decoding"]
            reply = ThinkingReplies()
            seal = run_model(run, reply)
            _, rows = live_runner.read_predictions(run, seal.manifest_digest)
            assert all(row["prediction"]["status"].startswith("valid_") for row in rows)
            assert rows[0]["usage"]["reasoning_tokens_native"] == 4
            assert "reasoning_tokens_native" not in rows[1]["usage"]
            assert all(row["reasoning_present"] and row["finish_reason"] == "stop" for row in rows)
            assert seal.manifest["summary"]["finish_reasons"] == {"stop": len(keys)}
            thinking[run.root] = seal.manifest_digest
            all_thinking[run.root] = (protocol, seal.manifest_digest)

        destination = tmp_path / "thinking" / protocol / "analysis"
        assert not opened
        with pytest.raises(ValueError, match="three explicit Thinking"):
            baseline_analysis.analyze_thinking_runs(dict(list(thinking.items())[:-1]), destination,
                                                    protocol=protocol, **flash_kwargs)
        assert not opened and not destination.exists()
        combined_thinking = baseline_analysis.analyze_thinking_runs(
            thinking, destination, protocol=protocol, **flash_kwargs)
        report = json.loads((combined_thinking.path / "analysis.json").read_bytes())
        assert len(opened) == 4 and snapshot() == originals
        assert report["coverage"] == joined["coverage"]
        assert len(report["system"]["cells"]) == 17
        assert report["historical_analysis_seals"] == scored["historical_analysis_seals"]
        for on, off in THINKING_PAIRS.items():
            on, off = method_prefix + on, method_prefix + off
            assert report["efficiency"][on]["reasoning_tokens_native"] == {"sum": 4, "observed_requests": 1}
            assert f"{on} - {off}" in report["system"]["paired_left_minus_right"]
            assert report["supplement"]["r3"]["by_epsilon"]["0.0"]["pairs"][off][on]["ties"] == 2

    opened.clear()
    final = baseline_analysis.analyze_deepseek_runs(
        flash, tmp_path / "joint-thinking", expected_runs=specs, thinking_runs=all_thinking,
        base_analysis=(combined.path, combined.manifest_digest), **flash_kwargs)
    report = json.loads((final.path / "analysis.json").read_bytes())
    assert len(report["system"]["cells"]) == 22
    assert report["base_analysis_seal"] == combined.manifest_digest
    assert all(report["system"]["cells"][name] == cell for name, cell in scored["system"]["cells"].items())
    assert len(opened) == 4 and snapshot() == originals


def test_independent_supplement_ties_jsd_and_position_invariance():
    import numpy as np

    from werewolf.tom_llm.evaluation import jensen_shannon, tie_aware_hit

    q = np.array([[1., 0., 0., 0., 0., 0.], [.5, .5, 0., 0., 0., 0.]])
    p = np.array([[0., 1., 0., 0., 0., 0.], [1 / 6] * 6])
    hits, sizes = tie_aware_hit(q, p)
    assert hits.tolist() == [0., 2 / 6] and sizes.tolist() == [1, 6]
    assert jensen_shannon(q, p)[0] == pytest.approx(math.log(2))
    perm = [2, 1, 5, 0, 3, 4]
    assert np.array_equal(tie_aware_hit(q[:, perm], p[:, perm])[0], hits)
    assert np.allclose(jensen_shannon(q[:, perm], p[:, perm]), jensen_shannon(p, q))
    assert np.array_equal(jensen_shannon(q, q), [0., 0.])
