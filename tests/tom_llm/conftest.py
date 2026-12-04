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
    monkeypatch.setattr(selection, "DEVELOPMENT_COUNT", 3)
    monkeypatch.setattr(selection, "VALIDATION_SIZE", 3)
    monkeypatch.setattr(selection, "TRAINING_SIZE", 2)
    monkeypatch.setattr(makto, "_open_epoch35_checkpoint", lambda _: checkpoint)
    _, frozen = selection.open_selection(split.artifact.path, checkpoint="mock")
    tasks = [t for _, prefixes in experiment.public_games(split, collection, frozen)
             for t in experiment.public_tasks(prefixes, condition="raw-non-thinking")]
    keys = experiment.row_keys(tasks)
    monkeypatch.setattr(experiment, "SELECTION_DIGEST", digest(frozen))
    monkeypatch.setattr(experiment, "PUBLIC_ROWS_DIGEST", digest(keys))
    monkeypatch.setattr(experiment, "PUBLIC_COUNTS", (3, len({k[:2] for k in keys}), len(keys)))
    return SimpleNamespace(collection=collection, split=split, validation=validation, checkpoint=checkpoint,
                           kwargs={"split_path": split.artifact.path, "collection": collection,
                                   "checkpoint": tmp_path / "checkpoint"})


@pytest.fixture
def make_run(tmp_path, development):
    def create(*, condition="raw-non-thinking", count=100, smoke=False):
        root = tmp_path / "smoke" if smoke else tmp_path
        return experiment.prepare_run(root / condition, run_id=condition, smoke=smoke,
                                      count_tokens=lambda _: count, **development.kwargs)
    return create


class Replies:
    """Mock 只替换 HTTP，按实际 Schema 构造正确的六席。"""
    def __init__(self, content=None, failure=None, *, value=1):
        self.calls = []
        self.content = content
        self.failure = failure
        self.value = value

    def send(self, request, task_id):
        self.calls.append((request, task_id))
        if self.failure:
            raise self.failure
        props = request["response_format"]["json_schema"]["schema"]["properties"]["weights"]
        content = json.dumps({"weights": dict.fromkeys(props["required"], self.value)})
        message = {"role": "assistant", "content": self.content if self.content is not None else content}
        return json.dumps({"model": request["model"], "id": task_id,
                           "choices": [{"index": 0, "message": message,
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
