"""合成 Seal 验证、严格联结和游戏级统计。"""

from itertools import product
import json
import math
from pathlib import Path

import pytest

from tests.tom.test_final_lifecycle import independent_test_case
from tests.tom_llm.conftest import Replies
from werewolf.artifact_io import sha256_bytes
from werewolf.tom import final_evaluation
from werewolf.tom.protocol import bootstrap_indices
from werewolf.tom_llm import reference, selection
from werewolf.tom_llm.baseline_analysis import analyze_runs
from werewolf.tom_llm.evaluation import compare
from werewolf.tom_llm.experiment import row_keys
from werewolf.tom_llm.live_runner import run_model
from werewolf.tom_llm.prompt import HISTORIES, OUTPUTS


def test_report_checks_all_seals_before_supervision_and_publishes_game_macro(make_run, development, tmp_path, monkeypatch):
    sealed = {}
    for history, output in product(HISTORIES, OUTPUTS):
        name = f"{history}-{output}"
        run = make_run(name=name, history=history, output=output)
        seal = run_model(run, Replies("bad json" if name == "raw-weight" else None))
        sealed[run.root] = seal.manifest_digest

    original = Path.open
    gold = []
    def track_open(path, *args, **kw):
        if path.name in {"belief_observations.jsonl", "private_replay_evidence.json"}:
            gold.append(path)
            assert path.parents[1].name in run.record["selection"]["game_bundles"]
        return original(path, *args, **kw)
    monkeypatch.setattr(Path, "open", track_open)
    destination = tmp_path / "analysis"
    bad = {**sealed, run.root: "0" * 64}
    with pytest.raises(ValueError, match="seal identity"):
        analyze_runs(bad, destination, **development.kwargs)
    assert not gold and not destination.exists()

    artifact = analyze_runs(sealed, destination, **development.kwargs)
    report = json.loads((artifact.path / "analysis.json").read_bytes())
    assert len(gold) == 4 and report["mode"] == "mock" and report["epoch35_unmixed"] is None
    assert report["coverage"]["public_requests_per_condition"] == len(run.tasks)
    assert report["coverage"]["primary"] == report["system"]["row_count"] > 0
    assert report["coverage"]["games"] == 2 and len(report["system"]["paired_left_minus_right"]) == 10
    assert report["diagnostics"]["raw/weight"]["public"]["invalid"] == len(run.tasks)
    assert report["system"]["cells"]["raw/weight"]["kl"] == report["system"]["cells"]["uniform"]["kl"]
    assert report["legal_only"]["raw/weight"]["row_count"] == report["common_legal"]["row_count"] == 0
    assert report["bootstrap"]["replicates"] == 10000
    with pytest.raises(ValueError, match="new Analysis"):
        analyze_runs(sealed, destination, **development.kwargs)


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
    valid = {"status": "valid", "failure_type": None, "raw_values": [1, 0, 0, 0, 0, 0],
             "probability": [0, 1, 0, 0, 0, 0, 0]}
    invalid = {"status": "invalid", "failure_type": "all_zero_weight", "raw_values": [0]*6, "probability": None}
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
    assert result["diagnostics"]["A"]["primary"]["raw_zero_rows"] == 2
    with pytest.raises(ValueError, match="coverage"):
        compare(gold, {"A": a[1:]}, ["a", "b"])
    with pytest.raises(ValueError, match="coverage"):
        compare(gold, {"A": [*a, a[0]]}, ["a", "b"])
