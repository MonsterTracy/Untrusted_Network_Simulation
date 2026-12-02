"""用小型合成载荷验证合法分区 Reader，无需历史构建器。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tests.observer_dtrs.conftest import prefix_for
from werewolf.artifact_io import ArtifactValidationError, canonical_json_bytes, canonical_jsonl_bytes, publish_artifact, sha256_bytes
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.observer_dtrs.context import CONTEXT_VERSION, contexts_for_pre
from werewolf.observer_dtrs.dataset import ACCESS_POLICY, DATASET_TYPE, DATASET_VERSION, LegalDatasetRow, open_dataset, sample_id
from werewolf.observer_dtrs.features import FEATURE_VERSION, observer_features
from werewolf.observer_dtrs.probabilities import ProbabilityRow


@pytest.fixture
def published(tmp_path):
    files = {f"restricted/{name}.json": b"{}" for name in ("audit", "implementation_sources", "upstream_manifests")}
    games = []
    for fold in range(5):
        game = f"synthetic-{fold}"
        prefix = prefix_for(game_id=game)
        rows = []
        for context in contexts_for_pre(prefix, ("player1", "player2")):
            probability = ProbabilityRow(
                game, context.boundary_id, context.prefix_digest, context.observer_id,
                tuple(0.0 if seat == context.observer_id else 1 / 6 for seat in PLAYER_IDS),
            )
            rows.append(LegalDatasetRow(sample_id(context), context, probability, observer_features(context, probability)))
        games.append({"game_id": game, "fold_index": fold, "pre_count": 1, "row_count": len(rows),
                      "sample_ids_digest": sha256_bytes(canonical_json_bytes([row.sample_id for row in rows]))})
        files[f"legal/games/{game}.jsonl"] = canonical_jsonl_bytes([row.to_record() for row in rows])
        for part in ("supervision", "provenance"):
            files[f"restricted/{part}/{game}.jsonl"] = b""
    return publish_artifact(tmp_path / "dataset", manifest_fields={
        "artifact_type": DATASET_TYPE, "schema_version": DATASET_VERSION, "artifact_identity": "synthetic",
        "access_policy": ACCESS_POLICY, "versions": {"context": CONTEXT_VERSION, "features": FEATURE_VERSION},
        "games": games, "coverage": {"game_count": 5, "canonical_pre_count": 5, "oof_prediction_row_count": 35,
                                     "oof_fold_prediction_counts": [7] * 5,
                                     "sample_count": sum(game["row_count"] for game in games), "wolf_pre_count": 5},
        "origins": {}, "implementation": {}, "runtime": {}, "source_locations": {},
    }, files=files)


def test_partition_does_not_open_other_games_or_restricted_payloads(published, monkeypatch):
    artifact = published
    game = artifact.manifest["games"][2]["game_id"]
    original = Path.read_bytes
    accessed = []

    def guarded(path):
        relative = path.relative_to(artifact.path).as_posix()
        accessed.append(relative)
        assert relative in {"manifest.json", f"legal/games/{game}.jsonl"}
        return original(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", guarded)
        view = open_dataset(artifact.path, game_ids=(game,))
    assert {r.context.game_id for r in view.rows} == {game}
    assert f"legal/games/{game}.jsonl" in accessed
    for ids in ((), (game, game), ("unknown",)):
        with pytest.raises(ArtifactValidationError):
            open_dataset(artifact.path, game_ids=ids)


def test_legal_partition_keeps_trust_anchor_and_rejects_cross_game_rows(published, tmp_path):
    with pytest.raises(ArtifactValidationError, match="trust anchor"):
        open_dataset(published.path, expected_digest="f" * 64)
    payloads = {name: (published.path / name).read_bytes() for name in published.manifest["file_table"]}
    payloads["legal/games/synthetic-2.jsonl"] = payloads["legal/games/synthetic-0.jsonl"]
    fields = {k: v for k, v in published.manifest.items() if k not in ("file_table", "manifest_digest")}
    bad = publish_artifact(tmp_path / "cross-game", manifest_fields=fields, files=payloads)
    with pytest.raises(ArtifactValidationError, match="cross-game"):
        open_dataset(bad.path, game_ids=("synthetic-2",))


def test_legal_reader_imports_no_supervision_or_model_modules():
    code = "import sys,json;from werewolf.observer_dtrs.dataset import open_dataset;print(json.dumps(sorted(sys.modules)))"
    result = subprocess.run([sys.executable, "-B", "-c", code], check=True,
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2])
    modules = json.loads(result.stdout)
    assert not any(m.startswith(("werewolf.observer_dtrs.dataset_offline", "werewolf.observer_dtrs.labels",
        "werewolf.observer_dtrs.offline", "werewolf.observer_dtrs.oof", "werewolf.development_publication",
        "werewolf.phase2", "werewolf.tom", "torch", "sklearn")) for m in modules)
