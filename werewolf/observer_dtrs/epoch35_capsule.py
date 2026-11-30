"""Epoch 35 合成数据权重的独立推理封装。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from werewolf.artifact_io import canonical_json_bytes, publish_artifact, sha256_bytes, verify_artifact
from werewolf.artifact_io.tensor_state import decode_tensor_container
from werewolf.observer_dtrs.final_tom_capsule import (
    FILES, TEMPORAL_FILES, CapsulePredictor, public_contract, require, runtime_identity, sha, source_observation,
)
from werewolf.tom.qwen3_large import Qwen3ToMLarge, graph_identity
from werewolf.tom.state import restore_model_tensors
from werewolf.tom.temporal import DAY_FORMULA, TemporalCodeProvider, publish_temporal

TYPE = "observer_dtrs_epoch35_inference_capsule"
CHECKPOINT_DIGEST = "6229037415e6aec74f3e615f3f4838f269a6ff1634b6bd9e83dbd291b9ef1609"
MODEL_SHA256 = "28409af7d7584f85aef6f78ae0d1765908e56ad35562dc1137745e0b38abaa6a"
TRAINING_TEMPORAL_DIGEST = "16830ce07a968c5d8c811912f6b6b189fefffd1f296cae1e304b8b37111e48b6"
TRAINING_TEMPORAL_PARENT = "805f2695e16e6c176129854dcdc6dee8914d56062b0ead361ed72ea113493593"
TRAINED_MAX_DAY = 5
MAX_DAY = public_contract()["capacity"]["derived_day_capacity"]


def compile_epoch35_capsule(checkpoint_path, temporal_path, output):
    from werewolf.artifact_io import read_artifact_file
    from werewolf.tom.makto import _open_epoch35_checkpoint

    checkpoint = _open_epoch35_checkpoint(checkpoint_path)
    m = checkpoint.manifest
    payload = read_artifact_file(checkpoint, "model.bin")
    require(checkpoint.manifest_digest == CHECKPOINT_DIGEST and sha256_bytes(payload) == MODEL_SHA256,
            "Epoch 35 model payload identity mismatch")
    original = TemporalCodeProvider.explicit(temporal_path, TRAINING_TEMPORAL_PARENT)
    require(original.artifact_digest == m["binding"]["temporal_artifact_digest"] == TRAINING_TEMPORAL_DIGEST,
            "Epoch 35 training Temporal identity mismatch")
    with TemporaryDirectory() as scratch:
        path = Path(scratch).resolve() / "temporal"
        temporal = publish_temporal(path, MAX_DAY, CHECKPOINT_DIGEST)
        extended = TemporalCodeProvider.explicit(path, CHECKPOINT_DIGEST)
        require(original.day.shape == (TRAINED_MAX_DAY + 1, 128)
                and original.day.tobytes() == extended.day[:TRAINED_MAX_DAY + 1].tobytes()
                and original.phase.tobytes() == extended.phase.tobytes(), "Epoch 35 Temporal prefix bytes differ")
        spec = {"graph": graph_identity(), "public_contract": public_contract(),
                "model_container": m["containers"]["model"],
                "initialization_seed": m["binding"]["protocol"]["initialization_seed"],
                "training_temporal_digest": original.artifact_digest,
                "temporal_digest": temporal.manifest_digest, "day_formula": DAY_FORMULA,
                "trained_max_day": TRAINED_MAX_DAY, "max_day": MAX_DAY}
        return publish_artifact(output, manifest_fields={
            "artifact_type": TYPE, "schema_version": TYPE, "scope": "SYNTHETIC_EPOCH35",
            "checkpoint_digest": CHECKPOINT_DIGEST, "model_sha256": MODEL_SHA256,
            "training_temporal_digest": original.artifact_digest, "temporal_digest": temporal.manifest_digest,
            "graph_digest": spec["graph"]["graph_digest"],
        }, files={"model.bin": payload, "inference.json": canonical_json_bytes(spec),
                  **{f"temporal/{name}": (path / name).read_bytes() for name in TEMPORAL_FILES}})


class Epoch35CapsulePredictor(CapsulePredictor):
    """使用原生 Large 图恢复同一份冻结权重，复用已有公开 PRE 推理。"""

    def __init__(self, path, *, expected_manifest_digest, device="cpu"):
        sha(expected_manifest_digest)
        a = verify_artifact(path, expected_artifact_type=TYPE, expected_schema_version=TYPE)
        m = a.manifest
        require(a.manifest_digest == expected_manifest_digest and m["checkpoint_digest"] == CHECKPOINT_DIGEST
                and m["model_sha256"] == MODEL_SHA256 and set(m["file_table"]) == FILES,
                "Epoch 35 capsule identity mismatch")
        path = Path(path)
        spec = json.loads((path / "inference.json").read_bytes())
        require(spec["graph"] == graph_identity() and spec["public_contract"] == public_contract()
                and m["graph_digest"] == spec["graph"]["graph_digest"]
                and spec["trained_max_day"] == TRAINED_MAX_DAY and spec["max_day"] == MAX_DAY
                and spec["training_temporal_digest"] == m["training_temporal_digest"] == TRAINING_TEMPORAL_DIGEST,
                "Epoch 35 graph, public input or training Temporal identity mismatch")
        temporal = TemporalCodeProvider.explicit(path / "temporal", CHECKPOINT_DIGEST)
        require(temporal.artifact_digest == spec["temporal_digest"] == m["temporal_digest"]
                and temporal.day.shape == (MAX_DAY + 1, 128), "Epoch 35 deployment Temporal identity mismatch")
        payload = (path / "model.bin").read_bytes()
        require(sha256_bytes(payload) == MODEL_SHA256, "Epoch 35 raw model SHA mismatch")
        with torch.device("cpu"):
            model = Qwen3ToMLarge(temporal, initialization_seed=spec["initialization_seed"])
        restore_model_tensors(model, decode_tensor_container(spec["model_container"], payload, payload_path="model.bin"))
        self._device = torch.device(device)
        self._model = model.to(self._device).requires_grad_(False).eval()
        self._identity_bytes = canonical_json_bytes({
            "family": TYPE, "capsule_digest": a.manifest_digest, "checkpoint_digest": CHECKPOINT_DIGEST,
            "model_sha256": MODEL_SHA256, "training_temporal_digest": TRAINING_TEMPORAL_DIGEST,
            "temporal_digest": temporal.artifact_digest, "trained_max_day": TRAINED_MAX_DAY, "max_day": MAX_DAY,
            "graph_digest": m["graph_digest"], "loader_source": source_observation(),
            "runtime": runtime_identity(self._device),
        })
