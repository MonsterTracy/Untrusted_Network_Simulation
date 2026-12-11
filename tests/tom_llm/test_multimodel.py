import sys
from types import SimpleNamespace

import pytest

from tests.canonical_collection.test_structured_token_plan import _prefix
from werewolf.tom_llm.model_spec import BASELINE_MODEL, ModelSpec, check_cpu_parity, execution_settings, input_limit, wire
from werewolf.tom_llm.task import public_tasks


@pytest.mark.parametrize("condition", ["raw-non-thinking", "raw-thinking", "structured-non-thinking"])
def test_qwen35_wire_binds_model_template_decoding_and_six_seats(condition):
    model = ModelSpec(BASELINE_MODEL)
    thinking = condition == "raw-thinking"
    execution = execution_settings(model, condition)
    task = next(public_tasks([_prefix()], condition=condition))
    request = wire(task, model, execution)
    row = model.record()
    assert row["revision"] == row["tokenizer_revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert request["model"] == row["model"] and request["messages"] == task["messages"]
    assert {k: request[k] for k in ("temperature", "top_p", "n", "max_tokens", "seed")} == {
        "temperature": 0, "top_p": 1, "n": 1, "max_tokens": 2048 if thinking else 512, "seed": 1729}
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": thinking}, "include_reasoning": thinking, "top_k": -1, "min_p": 0}
    schema = request["response_format"]["json_schema"]["schema"]
    name = schema["required"][0]
    assert name == "weights" and schema["properties"][name]["properties"]["player2"]["maximum"] == 100
    assert schema["properties"][name]["required"] == [f"player{i}" for i in range(2, 8)]


@pytest.mark.parametrize(("thinking", "over"), [(False, False), (False, True), (True, False), (True, True)])
def test_native_token_budget_uses_full_messages_and_fails_without_truncation(tmp_path, monkeypatch, thinking, over):
    template = "native template"
    (tmp_path / "chat_template.jinja").write_text(template)
    model = ModelSpec(BASELINE_MODEL)
    condition = "raw-thinking" if thinking else "raw-non-thinking"
    execution = execution_settings(model, condition)
    count = input_limit(execution) + int(over)
    tasks = list(public_tasks([_prefix()], condition=condition))
    seen = []

    class Tokenizer:
        def get_chat_template(self):
            return template

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking, **options):
            assert add_generation_prompt and enable_thinking is thinking
            assert messages == tasks[len(seen)]["messages"]
            if tokenize:
                assert options == {"return_dict": False}
                seen.append(messages)
                return list(range(count))
            return "complete prompt"

        def encode(self, text, *, add_special_tokens):
            assert text == "complete prompt" and not add_special_tokens
            return list(range(count))

    def local(path, *, local_files_only, trust_remote_code):
        assert path == tmp_path and local_files_only and not trust_remote_code
        return Tokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=local)))
    if over:
        with pytest.raises(ValueError, match="exceeds context"):
            check_cpu_parity(tasks, model, tmp_path, execution)
    else:
        budget = check_cpu_parity(tasks, model, tmp_path, execution)
        assert [n for n, _ in budget] == [count] * len(tasks)
        assert len(seen) == len(budget)


def test_makto_qwen3_registry_and_template_still_available():
    from werewolf.tom_llm.model_spec import template_bytes

    model = ModelSpec("qwen3")
    assert model.record()["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    assert len(template_bytes(model)) > 100


def test_distribution_wire_reuses_public_history_decoding_and_bw100_validation():
    import json

    from werewolf.tom_llm.evaluation import distribution_diagnostics
    from werewolf.tom_llm.model_spec import LOCAL_MODELS
    from werewolf.tom_llm.output import INVALID, POSITIVE, ZERO, parse_task_output
    from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL, target_seats
    from werewolf.tom_llm.task import SET_REPORT_METHODS

    for condition in SET_REPORT_METHODS:
        model = ModelSpec(LOCAL_MODELS[condition])
        execution = execution_settings(model, condition)
        prefix = _prefix()
        dist = next(public_tasks([prefix], condition=condition, protocol=DISTRIBUTION_PROTOCOL))
        baseline = next(public_tasks([prefix], condition=condition, protocol=SET_PROTOCOL))
        historical = next(public_tasks([prefix], condition=condition))
        assert dist["messages"][1]["content"].rsplit("\n\n", 1)[0] == baseline["messages"][1]["content"].rsplit("\n\n", 1)[0]
        assert dist["messages"][0] != historical["messages"][0]
        request = wire(dist, model, execution)
        assert {**request, "messages": historical["messages"]} == wire(historical, model, execution)
        assert not execution["include_reasoning"] and execution["reasoning_parser"] is None
        assert execution["chat_template_kwargs"] == (
            {"enable_thinking": False} if model.key in {"qwen35", "qwen3", "gemma4"} else {})
        assert input_limit(execution) == 7680
        seats = target_seats(dist["observer"])
        weights = dict.fromkeys(seats, 0)
        payload = json.dumps({"weights": weights})
        zero = parse_task_output(payload, dist, finish_reason="stop")
        assert zero["status"] == ZERO and zero["probability"].count(1/6) == 6
        first = seats[0]
        good = parse_task_output(json.dumps({"weights": {**weights, first: 100}}), dist, finish_reason="stop")
        assert good["status"] == POSITIVE and max(good["probability"]) == 1
        for invalid in (payload.replace(f'"{first}": 0', f'"{first}":0,"{first}":1'),
                        json.dumps({"weights": {**weights, first: 100.01}}),
                        json.dumps({"weights": {**weights, first: float("nan")}}),
                        json.dumps({"weights": {**weights, first: True}}),
                        json.dumps({"weights": {**weights, "unknown": 0}})):
            assert parse_task_output(invalid, dist, finish_reason="stop")["status"] == INVALID
        result = distribution_diagnostics([{"prediction": x, "usage": {"output_tokens": 12}, "elapsed_seconds": .1}
                                           for x in (zero, good)])
        assert result["all_zero"] == result["positive_sum"] == 1
        assert result["weight_sum"]["mean"] == 50 and result["zero_weight_coordinates"] == 11
        assert result["tied_max_rows"] == 1


def test_distribution_smoke_uses_the_same_four_development_rows(development, tmp_path, monkeypatch):
    from werewolf.tom_llm import experiment, physical
    from werewolf.tom_llm.common import digest
    from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL

    name = "raw-non-thinking"
    spec = ModelSpec(BASELINE_MODEL)
    tasks = [t for _, pres in experiment.public_games(
        development.split, development.collection,
        experiment.open_selection(development.split.artifact.path, checkpoint="mock")[1])
        for t in public_tasks(pres, condition=name, protocol=SET_PROTOCOL)]
    keys = tuple((t["game_id"], t["boundary_id"], t["observer"]) for t in tasks[:4])
    monkeypatch.setattr(experiment, "SMOKE_TASKS", keys)
    monkeypatch.setattr(experiment, "source_identity", lambda: {"source_inventory_clean": True})
    assets = {"identity": "physical"}
    monkeypatch.setattr(physical, "verify_model", lambda *_: assets)
    monkeypatch.setattr(experiment, "check_cpu_parity", lambda rows, *_: [(100, "1"*64)] * len(rows))
    monkeypatch.setattr(experiment, "TEST_MODEL_BINDINGS", {name: (spec.digest, digest(assets))})
    runtime = {"gpu_uuid": experiment.TEST_GPU, "environment_prefix": experiment.TEST_ENV,
               "argv_options": {"model": "/models/mock"}}
    args = dict(run_id=name, runtime=runtime, protocol=DISTRIBUTION_PROTOCOL, **development.kwargs)
    with pytest.raises(ValueError, match="fixed Smoke or Independent Test"):
        experiment.prepare_run(tmp_path / "unsupported", **args)
    run = experiment.prepare_run(tmp_path / "distribution-smoke" / name, smoke=True, **args)
    opened = experiment.open_run(run.root, protocol=DISTRIBUTION_PROTOCOL)
    assert tuple((t["game_id"], t["boundary_id"], t["observer"]) for t in opened.tasks) == keys
    assert opened.record["scope"] == "smoke" and opened.record["selection"]["scope"] == "development"
    with pytest.raises(ValueError, match="schema_version"):
        experiment.open_run(run.root, protocol=SET_PROTOCOL)


@pytest.mark.parametrize(("condition", "key"), [
    ("qwen3-raw", "qwen3"), ("yi-raw", "yi"), ("mistral-raw", "mistral"),
    ("glm4-raw", "glm4"), ("ministral-raw", "ministral"),
])
def test_additional_local_models_use_same_public_rows_and_one_runner(make_run, condition, key):
    from tests.tom_llm.conftest import Replies
    from werewolf.tom_llm.experiment import open_run, row_keys
    from werewolf.tom_llm.live_runner import read_predictions, run_model

    baseline = make_run()
    run = make_run(condition=condition)
    opened = open_run(run.root)
    assert opened.spec == ModelSpec(key) and row_keys(opened.tasks) == row_keys(baseline.tasks)
    assert [task["messages"] for task in opened.tasks] == [task["messages"] for task in baseline.tasks]
    request = wire(opened.tasks[0], opened.spec, opened.record["execution"])
    assert request["model"] == opened.spec.record()["model"]
    assert request["extra_body"]["chat_template_kwargs"] == ({"enable_thinking": False} if key == "qwen3" else {})
    assert request["extra_body"].get("stop_token_ids", []) == ([7] if key == "yi" else [])
    with pytest.raises(ValueError, match="condition/model"):
        execution_settings(baseline.spec, condition)
    seal = run_model(opened, Replies())
    assert len(read_predictions(opened, seal.manifest_digest)[1]) == len(baseline.tasks)
    smoke = make_run(condition=condition, smoke=True)
    assert open_run(smoke.root).record["scope"] == "smoke"


def test_ministral_budget_uses_native_server_tokenizer(tmp_path, monkeypatch):
    model = ModelSpec("ministral")
    task = next(public_tasks([_prefix()], condition="ministral-raw"))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == task["messages"]
            assert kwargs == {"tokenize": True, "add_generation_prompt": True}
            return [1, 14, 52]

    def local(path, *, local_files_only):
        assert path == tmp_path and local_files_only
        return Tokenizer()

    monkeypatch.setitem(sys.modules, "vllm.tokenizers.mistral",
                        SimpleNamespace(MistralTokenizer=SimpleNamespace(from_pretrained=local)))
    assert check_cpu_parity([task], model, tmp_path, execution_settings(model, "ministral-raw"))[0][0] == 3


@pytest.mark.parametrize(("key", "stops", "kwargs"), [
    ("gemma4", [106, 50], {"enable_thinking": False}),
    ("hunyuan7b", [127967], {}),
])
def test_expansion_native_templates_and_stop_tokens_in_set_wire(tmp_path, key, stops, kwargs, monkeypatch):
    import hashlib
    import json
    from werewolf.tom_llm import model_spec
    from werewolf.tom_llm.prompt import SET_PROTOCOL

    rows = model_spec.registry()
    template = rows[key]["chat_template"]
    raw = "native chat template"
    template["sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    p = tmp_path / template["path"]
    p.write_text(json.dumps({"chat_template": raw}) if "json_key" in template else raw)
    monkeypatch.setattr(model_spec, "registry", lambda: rows)
    spec = ModelSpec(key)
    task = next(public_tasks([_prefix()], condition=key + "-raw", protocol=SET_PROTOCOL))
    settings = execution_settings(spec, task["condition"])
    request = wire(task, spec, settings)
    assert model_spec.template_bytes(spec, model_directory=tmp_path) == raw.encode()
    assert request["messages"] == task["messages"]
    assert request["extra_body"]["chat_template_kwargs"] == kwargs
    assert request["extra_body"]["stop_token_ids"] == stops
    assert "grammar" in request["extra_body"]["structured_outputs"]


@pytest.mark.parametrize(("content", "kind", "size"), [
    ('{"suspects":[]}', "valid_empty_set", 6),
    ('{"suspects":["player5","player2"]}', "valid_nonempty_set", 2),
    ('{"suspects":["player7","player6","player5","player4","player3","player2"]}', "valid_full_set", 6),
    ('{"suspects":["player2","player2"]}', "invalid", 0),
    ('{"suspects":["player1"]}', "invalid", 0),
    ('{"suspects":["player8"]}', "invalid", 0),
    ('{"suspects":[2]}', "invalid", 0),
    ('{"suspects":[],"weights":{}}', "invalid", 0),
    ('{"suspects":[],"suspects":[]}', "invalid", 0),
])
def test_set_uses_original_support_projection_and_preserves_raw_order(content, kind, size):
    import json
    from werewolf.tom_llm.output import parse_task_output, validate_prediction
    from werewolf.tom_llm.prompt import SET_PROTOCOL

    task = {"observer": 0, "protocol": SET_PROTOCOL}
    prediction = parse_task_output(content, task, finish_reason="stop")
    validate_prediction(prediction, task)
    assert prediction["status"] == kind
    if size:
        assert prediction["suspects"] == json.loads(content)["suspects"]
        p = prediction["probability"]
        assert p[0] == 0 and sum(p) == pytest.approx(1)
        assert [x for x in p if x] == [1 / size] * size
    else:
        assert prediction["suspects"] is prediction["probability"] is None


def test_set_scope_uses_fixed_public_smoke_and_seal_protocol(make_run, monkeypatch):
    from tests.tom_llm.conftest import Replies
    from werewolf.tom_llm import experiment
    from werewolf.tom_llm.live_runner import read_predictions, run_model
    from werewolf.tom_llm.prompt import SET_PROTOCOL

    baseline = make_run()
    monkeypatch.setattr(experiment, "SMOKE_TASKS", tuple(
        (t["game_id"], t["boundary_id"], t["observer"]) for t in baseline.tasks[:4]))
    smoke = make_run(protocol=SET_PROTOCOL, smoke=True)
    run = experiment.open_run(smoke.root, protocol=SET_PROTOCOL)
    assert run.protocol == SET_PROTOCOL and len(run.tasks) == 4
    assert "根键 weights" not in run.tasks[0]["messages"][1]["content"]
    replies = Replies()
    seal = run_model(run, replies)
    assert seal.manifest["schema_version"] == SET_PROTOCOL
    assert read_predictions(run, seal.manifest_digest)[0].manifest["summary"]["empty_set"] == 4
    assert all("grammar" in body["extra_body"]["structured_outputs"] and "response_format" not in body
               for body, _ in replies.calls)
    with pytest.raises(ValueError, match="Set requires"):
        make_run(condition="raw-thinking", protocol=SET_PROTOCOL)
def test_qwen3_thinking_uses_only_the_pinned_native_template(tmp_path, monkeypatch):
    from hashlib import sha256
    import json

    from werewolf.tom_llm import model_spec

    spec = model_spec.ModelSpec("qwen3")
    historical = model_spec.template_bytes(spec)
    raw = json.dumps({"chat_template": "frozen native template"}).encode()
    path = tmp_path / "tokenizer_config.json"
    path.write_bytes(raw)
    monkeypatch.setitem(spec._record["assets"]["tokenizer_config.json"], "sha256", sha256(raw).hexdigest())
    assert model_spec.template_bytes(spec, model_directory=tmp_path) == historical
    assert model_spec.template_bytes(spec, model_directory=tmp_path,
                                     reasoning_parser="qwen3") == b"frozen native template"
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="native tokenizer config drift"):
        model_spec.template_bytes(spec, model_directory=tmp_path, reasoning_parser="qwen3")
