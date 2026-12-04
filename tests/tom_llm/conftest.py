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
    def create(*, condition="raw-non-thinking", count=100, smoke=False, protocol=experiment.VERSION):
        root = tmp_path / "smoke" if smoke else tmp_path
        return experiment.prepare_run(root / condition, run_id=condition, smoke=smoke,
                                      count_tokens=lambda _: count, protocol=protocol, **development.kwargs)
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
        if "structured_outputs" in request.get("extra_body", request):
            content = '{"suspects":[]}'
        else:
            props = request["response_format"]["json_schema"]["schema"]["properties"]["weights"]
            content = json.dumps({"weights": dict.fromkeys(props["required"], self.value)})
        message = {"role": "assistant", "content": self.content if self.content is not None else content}
        return json.dumps({"model": request["model"], "id": task_id,
                           "choices": [{"index": 0, "message": message,
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})


@pytest.fixture
def cloud_run(tmp_path, development, monkeypatch):
    from werewolf.tom_llm.provider_semantics import CloudSpec

    split, chosen = selection.open_selection(development.split.artifact.path, checkpoint="mock")
    tasks = [t for _, prefixes in experiment.public_games(split, development.collection, chosen)
             for t in experiment.public_tasks(prefixes, condition="raw-non-thinking")]
    monkeypatch.setattr(experiment, "SMOKE_TASKS", tuple(
        (t["game_id"], t["boundary_id"], t["observer"]) for t in tasks[:4]))

    def create(provider, *, smoke=True, request_limit=None):
        specs = {
            "deepseek": ("chat_completions", "https://api.deepseek.com/chat/completions", "deepseek-flash", "DEEPSEEK_API_KEY"),
            "openai": ("responses", "https://api.openai.com/v1/responses", "gpt-6.2-sol", "OPENAI_API_KEY"),
            "gemini": ("generate_content",
                       "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
                       "gemini-3.8-flash", "GEMINI_API_KEY"),
        }
        interface, endpoint, model, credential = specs[provider]
        name = f"{provider}-raw"
        spec = CloudSpec(dict(run_id=name, provider=provider, interface=interface, endpoint=endpoint,
                              request_model=model, expected_response_identity=model, history="raw", reasoning="low",
                              input_token_budget=8000, max_output_tokens=2048, timeout_seconds=120,
                              credential_env=credential))
        return experiment.prepare_run(tmp_path / name, run_id=name, cloud_spec=spec, smoke=smoke,
                                      count_tokens=lambda _: 100, request_limit=request_limit, **development.kwargs)
    return create


class NativeReplies:
    """合成各厂商非流式响应，测试不访问网络。"""

    def __init__(self, run, statuses=("positive", "zero", "invalid", "length")):
        self.run = run
        self.statuses = statuses
        self.calls = []

    def send(self, request, request_id):
        index = len(self.calls)
        self.calls.append((request, request_id))
        spec = self.run.spec.record()
        identity, provider = spec["expected_response_identity"], spec["provider"]
        model = "different-model" if self.statuses[index % len(self.statuses)] == "wrong_model" else identity
        state = self.statuses[index % len(self.statuses)]
        from werewolf.tom_llm.prompt import target_seats

        seats = target_seats(self.run.tasks[index]["observer"])
        weights = dict.fromkeys(seats, 0 if state == "zero" else 1)
        final = "bad json" if state == "invalid" else json.dumps({"weights": weights})
        if provider == "deepseek":
            body = {"object": "chat.completion", "model": model, "id": request_id, "system_fingerprint": "backend",
                    "choices": [{"index": 0, "finish_reason": {"length": "length", "refusal": "content_filter"}
                                 .get(state, "stop"), "message": {
                                     "role": "user" if state == "wrong_role" else "assistant",
                                     "content": final, "reasoning_content": "separate thought"}}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100,
                              "prompt_cache_hit_tokens": 15, "prompt_cache_miss_tokens": 75}}
        elif provider == "openai":
            content = {"type": "refusal", "refusal": "declined"} if state == "refusal" else {
                "type": "output_text", "text": final}
            status = "incomplete" if state == "length" else "completed"
            body = {"object": "response", "model": model, "id": request_id, "status": status,
                    "incomplete_details": {"reason": "max_output_tokens"} if state == "length" else None,
                    "output": [{"type": "reasoning"}, {"type": "message", "status": status,
                                "role": "user" if state == "wrong_role" else "assistant", "content": [content]}],
                    "usage": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100,
                              "input_tokens_details": {"cached_tokens": 15},
                              "output_tokens_details": {"reasoning_tokens": 4}}}
        else:
            body = {"modelVersion": model, "responseId": request_id,
                    "candidates": [{"finishReason": {"length": "MAX_TOKENS", "refusal": "SAFETY"}.get(state, "STOP"),
                                    "content": {"role": "user" if state == "wrong_role" else "model",
                                                "parts": [{"thought": True, "text": "thought"}, {"text": final}]}}],
                    "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 6,
                                      "thoughtsTokenCount": 4, "totalTokenCount": 100, "cachedContentTokenCount": 15}}
        return {"body": json.dumps(body), "http_status": 200, "response_headers": {}, "credential_redacted": False}
