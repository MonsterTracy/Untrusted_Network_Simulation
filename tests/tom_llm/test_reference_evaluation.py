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
    source = {**experiment.source_identity(), "source_inventory_clean": True}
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
    from werewolf.tom_llm.task import SET_CONDITIONS

    set_seals = {}
    # 复用合成公开输入和同一个 Epoch 35 参考。
    for name in SET_CONDITIONS:
        item = experiment.prepare_run(tmp_path / "set" / name, run_id=name, protocol=SET_PROTOCOL,
                                      count_tokens=lambda _: 100, **development.kwargs)
        set_seals[item.root] = run_model(item, Replies()).manifest_digest
    declared_set = dict.fromkeys(SET_CONDITIONS)
    wrong = {path: value for path, value in set_seals.items() if path.name != "raw-non-thinking"}
    wrong.update({path: value for path, value in sealed.items() if path.name == "raw-non-thinking"})
    with pytest.raises(ValueError, match="unsupported schema_version"):
        analyze_runs(wrong, tmp_path / "wrong-protocol", expected_runs=declared_set, protocol=SET_PROTOCOL, **kwargs)
    result = analyze_runs(set_seals, tmp_path / "set-analysis", expected_runs=declared_set,
                          protocol=SET_PROTOCOL, **kwargs)
    set_report = json.loads((result.path / "analysis.json").read_bytes())
    assert result.manifest["schema_version"] == SET_PROTOCOL
    assert set(set_report["system"]["cells"]) == {*SET_CONDITIONS, "epoch35", "uniform"}
    assert set_report["common_legal"]["row_count"] == set_report["coverage"]["primary"]
    assert set_report["diagnostics"]["raw-non-thinking"]["public"]["empty_set_rate"] == 1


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
