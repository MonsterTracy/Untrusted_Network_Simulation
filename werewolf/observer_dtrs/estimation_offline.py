"""旧估计器 Artifact 的发布与校验，供模型 I/O 回归使用。"""

from pathlib import Path

from werewolf.artifact_io import (
    canonical_json_bytes, publish_artifact, read_artifact_file, sha256_bytes, verify_artifact,
)
from werewolf.observer_dtrs.estimation import FittedModel, VERSION, validate_model


def implementation_digest():
    root = Path(__file__).parent
    paths = ("d2_protocol.py", "splits.py", "estimation.py", "estimation_offline.py", "scoring.py")
    return sha256_bytes(canonical_json_bytes({name: sha256_bytes((root / name).read_bytes()) for name in paths}))


def publish_model(destination, model, *, protocol):
    validate_model(model, protocol)
    m = model.record
    return publish_artifact(destination, manifest_fields={
        "artifact_type": "observer_dtrs_eq_probability_model", "schema_version": VERSION,
        "protocol_digest": protocol.digest, "model_digest": model.digest, "source": m["source"],
        "model_id": m["model_id"], "parameters": m["parameters"]}, files={"model.json": model.payload})


def read_model(path, *, expected_manifest_digest, protocol):
    a = verify_artifact(path, expected_artifact_type="observer_dtrs_eq_probability_model",
                        expected_schema_version=VERSION)
    if a.manifest_digest != expected_manifest_digest or set(a.manifest["file_table"]) != {"model.json"}:
        raise ValueError("estimator artifact identity mismatch")
    model = FittedModel(read_artifact_file(a, "model.json"))
    validate_model(model, protocol)
    if any(canonical_json_bytes(a.manifest[key]) != canonical_json_bytes(model.record[key])
           for key in ("protocol_digest", "source", "model_id", "parameters")) or a.manifest["model_digest"] != model.digest:
        raise ValueError("estimator manifest/payload mismatch")
    return model
