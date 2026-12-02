"""Synthetic selected-M3 final fit and pure runtime inference checks."""

from hashlib import sha256
import inspect
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from werewolf.interventions import offline
from werewolf.interventions.mapper import final_fit as final
from werewolf.interventions.mapper import runtime
from werewolf.artifact_io import (
    canonical_json_bytes, publish_artifact, sha256_bytes,
)
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.interventions.mapper.model import OOFProvenance, fit_full_development


def rows():
    result = []
    for fold in range(5):
        game = f"game-{fold}"
        for index in range(4):
            phase = "speech_pk" if fold % 2 else "speech"
            z = offline.R2Input(.1 + .08 * index + .01 * fold,
                -.3 + .1 * index - .02 * fold, .02 * (index + fold),
                .15 * index + .03 * fold, phase, 2 + fold % 3,
                2 + fold % 4, index % 3)
            result.append(offline.CandidateRow(game, f"boundary-{fold}", "player1",
                phase, f"player{index + 3}", fold, f"prefix-{fold}", (2, 5),
                (index + fold) % 3 == 0, z, offline.ResolvedOutcome.NO_EXILE))
    return tuple(result)


def oof_provenance():
    return OOFProvenance(offline.OOF_SEAL_DIGEST, "a" * 64,
        {fold: sha256(f"prediction-{fold}".encode()).hexdigest()
         for fold in range(5)})


def patch_synthetic_counts(monkeypatch):
    examples = rows()
    monkeypatch.setattr(offline, "EXPECTED_GAMES", len({row.game_id for row in examples}))
    monkeypatch.setattr(offline, "EXPECTED_CANDIDATES", len(examples))
    monkeypatch.setattr(runtime, "EXPECTED_POSITIVES", sum(row.theta_ac for row in examples))
    return examples


def publish_mapper_fixture(path, fitted, examples):
    model = fitted.manifest
    return publish_artifact(path, manifest_fields={
        "artifact_type": "phase2_full_development_oof_mapper", "schema_version": final.FINAL_VERSION,
        "semantics": "full-development mapper trained on OOF-Q features",
        "probability_name": "p_tilde", "calibration": "none",
        "selected_development_study": {"manifest_digest": final.STUDY_DIGEST},
        "inputs": {"qwen3_oof_evaluation_seal_digest": offline.OOF_SEAL_DIGEST},
        "training": {"game_digest": model["training_game_digest"], "candidate_rows": len(examples),
                     "theta_positive_rows": sum(row.theta_ac for row in examples)},
        "source": source_record(),
        "model": {"model_digest": model["model_digest"], "spec": model["model_spec"],
                  "feature_contract_version": model["feature_contract_version"],
                  "feature_order": model["preprocessing"]["columns"],
                  **{key: model[key] for key in ("preprocessing", "coefficient", "intercept")}},
    }, files={"model.json": canonical_json_bytes(model)})


def uniform_q():
    q = np.full((7, 7), 1 / 6, dtype=np.float64)
    np.fill_diagonal(q, 0.0)
    return q


def source_record():
    return {"commit": "b" * 40, "source_sha256": {
        "werewolf/interventions/offline.py": sha256_bytes(Path(offline.__file__).read_bytes()),
        "werewolf/interventions/mapper/model.py": sha256_bytes(Path(final.mapper.__file__).read_bytes()),
        "werewolf/interventions/mapper/runtime.py": sha256_bytes(Path(runtime.__file__).read_bytes()),
    }}


def test_runtime_q_schema_validation():
    valid = uniform_q()
    np.testing.assert_array_equal(runtime.validate_final_q(valid), valid)
    invalid = []
    invalid.append(valid[:6])
    diagonal = valid.copy(); diagonal[0, 0] = .1; invalid.append(diagonal)
    negative = valid.copy(); negative[0, 1] = -.1; invalid.append(negative)
    nan = valid.copy(); nan[0, 1] = float("nan"); invalid.append(nan)
    wrong_sum = valid.copy(); wrong_sum[0, 1] = 0.; invalid.append(wrong_sum)
    invalid.append(np.ones((7, 7), dtype=bool))
    for q in invalid:
        with pytest.raises(runtime.RuntimeMapperError):
            runtime.validate_final_q(q)


def test_runtime_observer_mask_raw_mu_delta_and_population_sigma():
    q = uniform_q()
    # Alive non-wolf observers are p3, p4, p5; p3 cannot observe itself.
    for observer in ("player4", "player5"):
        i = PLAYER_IDS.index(observer)
        q[i] = 0.0
        q[i, PLAYER_IDS.index("player3")] = .1
        q[i, PLAYER_IDS.index("player6")] = .5  # Dead target retains raw Q mass.
        other = [seat for seat in range(7) if seat not in
                 (i, PLAYER_IDS.index("player3"), PLAYER_IDS.index("player6"))]
        for seat in other:
            q[i, seat] = .4 / len(other)
    alive = PLAYER_IDS[:5]
    z = runtime.build_runtime_z(q, alive=alive,
        known_wolves=frozenset(("player1", "player2")), acting_wolf="player1",
        candidate_j="player3", phase="speech", public_speaker_queue=alive,
        competition=alive)
    assert z.audience_size == 2
    assert z.mu == pytest.approx(.1)  # No alive-target renormalization.
    nonwolves = {"player3", "player4", "player5"}
    means = {target: np.mean([q[PLAYER_IDS.index(observer), PLAYER_IDS.index(target)]
             for observer in nonwolves - {target}]) for target in alive}
    assert z.delta == pytest.approx(means["player3"] - max(
        value for target, value in means.items() if target != "player3"))
    assert z.sigma == pytest.approx(0.)
    assert z.remaining_speakers_before_vote == 4


def test_runtime_sigma_single_observer_and_frozen_entropy_m_one():
    q = uniform_q()
    alive = PLAYER_IDS[:4]
    wolves = frozenset(("player1", "player2"))
    z = runtime.build_runtime_z(q, alive=alive, known_wolves=wolves,
        acting_wolf="player1", candidate_j="player3", phase="speech",
        public_speaker_queue=alive, competition=alive)
    assert z.audience_size == 1 and z.sigma == 0.
    # The frozen R2 helper defines m=1 as H=0. Under current legal wolf-speaker
    # PK rules this edge cannot arise in runtime, because the wolf joins C.
    q_by_observer = {player: tuple(map(float, q[PLAYER_IDS.index(player)]))
                     for player in ("player3", "player4")}
    edge = offline.r2_input(alive, wolves, ("player3", "player4"), "player3",
                            q_by_observer, phase="speech_pk", remaining=0)
    assert edge.h == 0.


def test_runtime_pk_entropy_conditions_on_public_competition():
    q = uniform_q()
    # Place substantial mass on a dead target; entropy must renormalize only
    # inside the public tie set, while mu/delta continue to use raw masses.
    for observer, selected in (("player4", {"player1": .05, "player3": .15}),
                               ("player5", {"player1": .05, "player3": .15,
                                            "player4": .1})):
        index = PLAYER_IDS.index(observer)
        q[index] = 0.0
        q[index, PLAYER_IDS.index("player6")] = .5
        for target, mass in selected.items():
            q[index, PLAYER_IDS.index(target)] = mass
        unused = [seat for seat in range(7) if seat != index and q[index, seat] == 0]
        remainder = (1.0 - q[index].sum()) / len(unused)
        for seat in unused:
            q[index, seat] = remainder
    alive = PLAYER_IDS[:5]
    competition = ("player1", "player3", "player4")
    z = runtime.build_runtime_z(q, alive=alive,
        known_wolves=frozenset(("player1", "player2")), acting_wolf="player1",
        candidate_j="player3", phase="speech_pk",
        public_speaker_queue=competition, competition=competition)
    h4 = -sum(p * math.log(p) for p in (.25, .75)) / math.log(2)
    h5 = -sum(p * math.log(p) for p in (1 / 6, .5, 1 / 3)) / math.log(3)
    assert z.h == pytest.approx((h4 + h5) / 2)
    assert z.mu == pytest.approx(.15)
    assert z.remaining_speakers_before_vote == 2


def test_runtime_feature_parity_and_uncalibrated_p_tilde(monkeypatch, tmp_path):
    examples = patch_synthetic_counts(monkeypatch)
    fitted = fit_full_development(examples, final.SELECTED_SPEC, oof_provenance())
    artifact = publish_mapper_fixture(tmp_path / "final", fitted, examples)
    monkeypatch.setattr(final.mapper, "_fit_mapper",
                        lambda *_args, **_kwargs: pytest.fail("runtime refit a mapper"))
    loaded = runtime.load_runtime_mapper_for_development(artifact.path,
        expected_manifest_digest=artifact.manifest_digest)
    assert loaded == runtime.load_runtime_mapper(artifact.path,
        expected_manifest_digest=artifact.manifest_digest)
    alive = PLAYER_IDS[:5]
    wolves = frozenset(("player1", "player2"))
    q = uniform_q()
    audit = loaded.infer(q, alive=alive, known_wolves=wolves,
        acting_wolf="player1", candidate_j="player3", phase="speech",
        public_speaker_queue=alive, competition=alive, audit=True)
    by_observer = {player: tuple(map(float, q[PLAYER_IDS.index(player)]))
                   for player in ("player3", "player4", "player5")}
    frozen = offline.r2_input(alive, wolves, alive, "player3", by_observer,
                              phase="speech", remaining=4)
    assert audit.z == frozen
    assert audit.observer_ids == ("player4", "player5")
    assert audit.feature_order == fitted.preprocessor.columns()
    np.testing.assert_allclose(audit.design_values,
        fitted.preprocessor.transform((SimpleNamespace(phase="speech", z=frozen),))[0])
    expected_score = float(fitted.estimator.decision_function(
        np.asarray(audit.design_values).reshape(1, -1))[0])
    assert audit.raw_score == pytest.approx(expected_score)
    assert 0 < audit.p_tilde < 1
    assert loaded.infer(q, alive=alive, known_wolves=wolves,
        acting_wolf="player1", candidate_j="player3", phase="speech",
        public_speaker_queue=alive, competition=alive) == audit.p_tilde
    assert not {"suspicion_support", "resolved_outcome", "v_ref", "y"} & set(
        inspect.signature(loaded.infer).parameters)


def test_runtime_rejects_illegal_queue_and_candidate():
    q = uniform_q()
    alive = PLAYER_IDS[:5]
    kwargs = dict(alive=alive, known_wolves=frozenset(("player1", "player2")),
        acting_wolf="player1", candidate_j="player3", phase="speech",
        public_speaker_queue=alive, competition=alive)
    with pytest.raises(runtime.RuntimeMapperError, match="competition or queue"):
        runtime.build_runtime_z(q, **{**kwargs, "public_speaker_queue": alive[:-1]})
    with pytest.raises(runtime.RuntimeMapperError):
        runtime.build_runtime_z(q, **{**kwargs, "candidate_j": "player2"})


HISTORICAL_SOURCE = "74049b2939fa1887be2d02fe592b3c0555bd0518"
HISTORICAL_RUNTIME_FILES = (
    "werewolf/phase2_offline.py",
    "werewolf/phase2_mapper.py",
    "werewolf/phase2_mapper_runtime.py",
)


def _source_blob(root, revision, relative):
    return subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{relative}"])


@pytest.mark.parametrize(("fault", "error"), [
    (None, None),
    ("historical", "runtime feature implementation differs"),
    ("source", "runtime feature implementation differs"),
    ("semantics", "semantics or study binding mismatch"),
    ("study", "semantics or study binding mismatch"),
    ("oof", "semantics or study binding mismatch"),
    ("model_digest", "final M3 model lineage"),
    ("model", "invalid frozen feature order"),
])
def test_mapper_loader_checks_current_source_and_frozen_model_lineage(monkeypatch, tmp_path, fault, error):
    examples = patch_synthetic_counts(monkeypatch)
    fitted = fit_full_development(examples, final.SELECTED_SPEC, oof_provenance())
    original = publish_mapper_fixture(tmp_path / "exact", fitted, examples)
    manifest = {k: v for k, v in original.manifest.items() if k not in ("manifest_digest", "file_table")}
    files = {n: (original.path / n).read_bytes() for n in original.manifest["file_table"]}
    if fault == "historical":
        root = Path(__file__).resolve().parents[2]
        manifest["source"] = {"commit": HISTORICAL_SOURCE, "source_sha256": {
            name: sha256_bytes(_source_blob(root, HISTORICAL_SOURCE, name))
            for name in HISTORICAL_RUNTIME_FILES
        }}
    elif fault == "source":
        manifest["source"]["source_sha256"]["werewolf/interventions/mapper/runtime.py"] = "0" * 64
    elif fault == "semantics": manifest["calibration"] = "new-calibration"
    elif fault == "study": manifest["selected_development_study"]["manifest_digest"] = "0" * 64
    elif fault == "oof": manifest["inputs"]["qwen3_oof_evaluation_seal_digest"] = "0" * 64
    elif fault == "model_digest":
        payload = json.loads(files["model.json"])
        payload["model_digest"] = manifest["model"]["model_digest"] = "0" * 64
        files["model.json"] = canonical_json_bytes(payload)
    elif fault == "model": manifest["model"]["coefficient"][0] += 1
    artifact = publish_artifact(tmp_path / "mapper-source-fixture", manifest_fields=manifest, files=files)
    if error is not None:
        with pytest.raises(runtime.RuntimeMapperError, match=error):
            runtime.load_runtime_mapper(artifact.path, expected_manifest_digest=artifact.manifest_digest)
    if fault == "source":
        with pytest.raises(runtime.RuntimeMapperError, match="artifact digest mismatch"):
            runtime.load_runtime_mapper_for_development(artifact.path,
                expected_manifest_digest=original.manifest_digest)
        return
    if error is not None and fault != "historical":
        with pytest.raises(runtime.RuntimeMapperError, match=error):
            runtime.load_runtime_mapper_for_development(artifact.path,
                expected_manifest_digest=artifact.manifest_digest)
        return
    loaded = runtime.load_runtime_mapper_for_development(artifact.path,
        expected_manifest_digest=artifact.manifest_digest)
    assert loaded.model_digest == fitted.manifest["model_digest"]
    result = loaded.infer(uniform_q(), alive=PLAYER_IDS[:5], known_wolves=frozenset(PLAYER_IDS[:2]),
        acting_wolf="player1", candidate_j="player3", phase="speech", public_speaker_queue=PLAYER_IDS[:5],
        competition=PLAYER_IDS[:5], audit=True)
    assert result.feature_order == fitted.preprocessor.columns() and 0 < result.p_tilde < 1
