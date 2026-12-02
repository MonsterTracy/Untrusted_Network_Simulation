"""读取旧 Backbone OOF 封存记录，供历史 Baseline Reference 使用。"""

import json
from pathlib import Path

import numpy as np

from werewolf.artifact_io import canonical_json_bytes, sha256_bytes, verify_artifact
from werewolf.tom.backbone_evaluation import PREDICTION_VERSION, REPORT_VERSION, VERSION as EVALUATION_VERSION
from werewolf.tom.backbone_execution import EXECUTION_VERSION, SEAL_VERSION, TERMINAL_VERSION
from werewolf.tom.backbone_model import ARCHITECTURES
from werewolf.tom.backbone_study import STUDY_VERSION
from werewolf.tom.protocol import BOOTSTRAP_VERSION

GAME_COUNT = 1500
REPLICATES = 10000
PREDICTION_FIELDS = set("game_id boundary_id observer prefix_digest plan_digest probability non_self_log_probability q label_observed observer_alive checkpoint_digest temporal_condition".split())


def _require(condition, message):
    if not condition:
        raise ValueError(message)

def _inputs(root, expected_seal_digest):
    report = verify_artifact(root / "seal", expected_artifact_type="backbone_oof_evaluation_report",
                             expected_schema_version=REPORT_VERSION)
    _require(report.manifest_digest == expected_seal_digest, "evaluation seal trust anchor mismatch")
    rm = report.manifest
    _require(set(rm) == {"artifact_type", "schema_version", "evaluation_digest", "training_execution_digest",
                         "training_seal_digest", "preparation", "training_source", "evaluation_source",
                         "predictions", "primary_row_bindings", "bootstrap", "cells",
                         "supplementary_top1_nu", "file_table", "manifest_digest"}
             and set(rm["file_table"]) == {"bootstrap_indices.bin"}, "evaluation seal schema mismatch")
    contract = verify_artifact(root / "contract", expected_artifact_type="backbone_oof_evaluation_contract",
                               expected_schema_version=EVALUATION_VERSION)
    cm = contract.manifest
    _require(contract.manifest_digest == rm["evaluation_digest"]
             and cm["evaluation_source"] == rm["evaluation_source"]
             and cm["training_execution_digest"] == rm["training_execution_digest"]
             and cm["training_seal_digest"] == rm["training_seal_digest"]
             and cm["preparation"] == rm["preparation"]
             and cm["training_source"] == rm["training_source"], "evaluation contract/seal binding mismatch")
    training_root = Path(cm["training_path"]).resolve(strict=True)
    execution = verify_artifact(training_root / "contract", expected_artifact_type="backbone_execution",
                                expected_schema_version=EXECUTION_VERSION)
    seal = verify_artifact(training_root / "seal", expected_artifact_type="backbone_execution_seal",
                           expected_schema_version=SEAL_VERSION)
    em, sm = execution.manifest, seal.manifest
    _require(execution.manifest_digest == rm["training_execution_digest"]
             and seal.manifest_digest == rm["training_seal_digest"]
             and em["preparation"] == rm["preparation"]
             and em["execution_source"] == rm["training_source"]
             and sm["execution_digest"] == execution.manifest_digest
             and sm["preparation"] == rm["preparation"]
             and sm["execution_source"] == rm["training_source"], "historical training binding mismatch")
    prepared = verify_artifact(em["prepared_path"], expected_artifact_type="backbone_tom_study",
                               expected_schema_version=STUDY_VERSION)
    pm = prepared.manifest
    _require(prepared.manifest_digest == rm["preparation"]["manifest_digest"]
             and pm["study_digest"] == rm["preparation"]["study_digest"]
             and pm["protocol_inputs"]["source"] == {key: rm["preparation"][key]
                                                        for key in ("source_revision", "implementation_digest")},
             "prepared study binding mismatch")
    primary = json.loads((prepared.path / "primary.json").read_bytes())
    _require(sha256_bytes(canonical_json_bytes(primary)) == pm["protocol_inputs"]["primary_digest"]
             and primary["metadata"] == pm["protocol_inputs"]["primary_identity"]
             and primary["metadata"]["population_identity"] == "non_wolf_alive",
             "prepared Primary population mismatch")
    return report, prepared, training_root, seal, primary["rows"]

def _bootstrap(report, folds):
    meta = report.manifest["bootstrap"]
    games = meta["game_ids"]
    _require(type(games) is list and len(games) == GAME_COUNT and games == sorted(set(games))
             and len(folds) == 5 and [row["fold"] for row in folds] == list(range(5)),
             "frozen game/fold coverage mismatch")
    fold_games = [row["held_out_game_ids"] for row in folds]
    _require(all(type(ids) is list and ids and len(ids) == len(set(ids))
                 and set(row["training_game_ids"]) == set(games) - set(ids)
                 for ids, row in zip(fold_games, folds, strict=True))
             and sorted(g for ids in fold_games for g in ids) == games, "held-out fold coverage mismatch")
    raw = (report.path / "bootstrap_indices.bin").read_bytes()
    _require(set(meta) == {"version", "seed", "game_ids", "indices_digest", "replicates", "confidence",
                           "sampling_unit", "interval_method"}
             and meta["version"] == BOOTSTRAP_VERSION and meta["replicates"] == REPLICATES
             and meta["confidence"] == .95 and meta["sampling_unit"] == "game"
             and meta["interval_method"] == "percentile_linear"
             and sha256_bytes(raw) == meta["indices_digest"]
             and len(raw) == REPLICATES * len(games) * 4, "sealed bootstrap binding mismatch")
    indices = np.frombuffer(raw, dtype="<i4").reshape(REPLICATES, len(games))
    _require(np.all(indices >= 0) and np.all(indices < len(games)), "bootstrap index out of range")
    return games, fold_games, indices, meta["indices_digest"]
