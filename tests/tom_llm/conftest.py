"""合成 Canonical 分区及原生 Runner 的独立传输替身。"""

import json
from types import SimpleNamespace

import pytest

from tests.development_publication.test_canonical_split_v2 import _collection
from werewolf.canonical_split import publish_canonical_split
from werewolf.development_publication import open_verified_collection
from werewolf.tom import makto
from werewolf.tom_llm import experiment, selection
from werewolf.tom_llm.common import digest


@pytest.fixture(scope="session")
def development_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("baseline-data")
    protocol, collection, replay = _collection(root, target=6, completed=6, test_count=1)
    verified = open_verified_collection(collection, replay_executor=replay)
    split = publish_canonical_split(verified, protocol, root / "split", split_id="split")
    return collection, split


@pytest.fixture
def development(development_artifacts, tmp_path, monkeypatch):
    collection, split = development_artifacts
    games = sorted(g["game_id"] for g in split.members("development"))
    validation = games[:3]
    checkpoint = SimpleNamespace(manifest_digest=makto.EPOCH35_DIGEST, manifest={"binding": {
        "split_manifest_digest": split.digest, "training_split": {
            "training_game_ids": games[3:], "validation_game_ids": validation,
            "validation_game_ids_digest": digest(validation),
        },
    }})
    monkeypatch.setattr(selection, "TEST_SPLIT_DIGEST", split.digest)
    monkeypatch.setattr(selection, "DEVELOPMENT_COUNT", 2)
    monkeypatch.setattr(selection, "VALIDATION_SIZE", 3)
    monkeypatch.setattr(selection, "TRAINING_SIZE", 2)
    monkeypatch.setattr(makto, "_open_epoch35_checkpoint", lambda _: checkpoint)
    return SimpleNamespace(collection=collection, split=split, validation=validation, checkpoint=checkpoint,
                           kwargs={"split_path": split.artifact.path, "collection": collection,
                                   "checkpoint": tmp_path / "checkpoint"})


@pytest.fixture
def make_run(tmp_path, development):
    def create(*, name="qwen", history="structured", output="probability", count=100):
        return experiment.prepare_run(tmp_path / name, run_id=name, history=history, output=output,
                                      count_tokens=lambda _: count, **development.kwargs)
    return create


class Replies:
    """Mock 只替换 HTTP；使用实际 JSON Schema 构造同席位的合法响应。"""
    def __init__(self, content=None, failure=None):
        self.calls = []
        self.content = content
        self.failure = failure

    def send(self, request, task_id):
        self.calls.append((request, task_id))
        if self.failure:
            raise self.failure
        properties = request["response_format"]["json_schema"]["schema"]["properties"]
        field, spec = next(iter(properties.items()))
        value = 1/6 if field == "probabilities" else 1
        content = json.dumps({field: dict.fromkeys(spec["required"], value)})
        return json.dumps({"model": request["model"], "id": task_id,
                           "choices": [{"message": {"content": self.content if self.content is not None else content},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
