"""用合成 PRE 和 HTTP 回包核验 DeepSeek Responses，测试不访问真实 API。"""

from dataclasses import replace
from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from werewolf.artifact_io import canonical_json_bytes
from werewolf.tom_llm import api_smoke, experiment, live_runner, operations, selection
from werewolf.tom_llm.common import digest, strict_json
from werewolf.tom_llm.live_runner import HttpsTransport, Journal, NotExecuted, OutcomeUnknown, prediction_row
from werewolf.tom_llm.model_spec import wire
from werewolf.tom_llm.output import INVALID, POSITIVE, ZERO, EMPTY_SET, FULL_SET
from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL, target_seats
from werewolf.tom_llm.provider_semantics import DEEPSEEK_DOCUMENTED_VERSION, DEEPSEEK_RESPONSES, open_cloud_spec
from werewolf.tom_llm.task import ROW_FIELDS, public_tasks

SET, DISTRIBUTION = DEEPSEEK_RESPONSES
RUN_IDS = (SET, DISTRIBUTION)


def responses_spec(name):
    return open_cloud_spec({
        "run_id": name, "provider": "deepseek", "interface": "responses", "history": "raw",
        "endpoint": "https://api.deepseek.com/responses", "request_model": "deepseek-flash",
        "expected_response_identity": "deepseek-flash", "reasoning": "none", "max_output_tokens": 512,
        "input_token_budget": 10_000, "timeout_seconds": 60, "credential_env": "DEEPSEEK_API_KEY",
    })


def response(final_text, *, reply_id="mock-response", **updates):
    return {"object": "response", "status": "completed", "id": reply_id, "model": "deepseek-flash",
            "created_at": 1796900000, "reasoning": {"effort": "none"}, "temperature": 0.0,
            "max_output_tokens": 512, "tools": [], "tool_choice": "none",
            "output": [{"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
                        "content": [{"type": "output_text", "text": final_text}]}],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                      "input_tokens_details": {"cached_tokens": 30}, "output_tokens_details": {"reasoning_tokens": 0}},
            **updates}


def receipt(body):
    return {"body": canonical_json_bytes(body).decode(), "http_status": 200, "credential_redacted": False,
            "response_headers": {}}


class MockResponses:
    def __init__(self, content=None):
        self.calls = []
        self.content = content

    def send(self, request, request_id):
        self.calls.append((request, request_id))
        spec = request["text"]["format"]
        properties = spec["schema"]["properties"]
        text = (json.dumps({"suspects": []}) if "suspects" in properties
                else json.dumps({"weights": dict.fromkeys(properties["weights"]["required"], 1)}))
        return receipt(response(self.content if self.content is not None else text, reply_id=request_id,
                                text={"format": spec}))


@pytest.fixture
def make_responses_run(development, tmp_path, monkeypatch):
    monkeypatch.setattr(selection, "TEST_SIZE", 1)
    monkeypatch.setattr(selection, "TEST_COUNT", 1)
    split, chosen = selection.open_selection(development.kwargs["split_path"], scope=experiment.TEST_SCOPE)
    prefixes = [p for _, pres in experiment.public_games(split, development.collection, chosen) for p in pres]
    keys = experiment.row_keys(public_tasks(prefixes, condition="qwen3-raw", protocol=SET_PROTOCOL))
    monkeypatch.setattr(experiment, "TEST_PUBLIC_COUNTS", (1, len(prefixes), len(keys)))
    monkeypatch.setattr(experiment, "TEST_SELECTION_DIGEST", digest(chosen))
    monkeypatch.setattr(experiment, "TEST_PUBLIC_ROWS_DIGEST", digest(keys))
    monkeypatch.setattr(experiment, "TEST_PROMPT_TASK_DIGESTS", {
        protocol: digest([digest(t) for t in public_tasks(prefixes, condition="raw-non-thinking", protocol=protocol)])
        for protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)})

    def make(name=SET, *, extra_attempts=0, live=False):
        spec = responses_spec(name)
        return experiment.prepare_run(tmp_path / name, run_id=name, cloud_spec=spec, protocol=spec.protocol,
                                      scope=experiment.TEST_SCOPE, count_tokens=None if live else lambda _: 0,
                                      request_limit=len(keys),
                                      physical_attempt_limit=len(keys) + extra_attempts, **development.kwargs)

    return make, prefixes


@pytest.fixture(params=RUN_IDS)
def replacement_case(request, make_responses_run, tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from werewolf.tom_llm import multimodel, responses_recovery

    prior_source = {"source_revision": "a" * 40, "source_inventory_clean": True}
    new_source = {**prior_source, "source_revision": "b" * 40}
    monkeypatch.setattr(experiment, "source_identity", lambda: prior_source)
    monkeypatch.setattr(live_runner, "source_identity", lambda: new_source)
    monkeypatch.setattr(multimodel, "source_identity", lambda: new_source)
    check_window = responses_recovery.check_dispatch_window
    monkeypatch.setattr(responses_recovery, "check_dispatch_window", lambda authority: check_window(
        authority, datetime(2026, 12, 12, 12, tzinfo=timezone.utc)))
    make, _ = make_responses_run
    original = make(request.param, extra_attempts=3, live=True)

    class Interrupted(MockResponses):
        def send(self, request, request_id):
            if len(self.calls) == 2:
                raise OutcomeUnknown("simulated HTTP 522")
            return super().send(request, request_id)

    with pytest.raises(OutcomeUnknown, match="unknown"):
        live_runner.run_model(original, Interrupted())
    journal = Journal(original)
    assert len(journal.rows) == 2 and journal.attempts == 3
    binding = responses_recovery.replacement_binding(journal)
    place = tmp_path / "continuation" / original.key
    authority = responses_recovery.prepare_replacement(
        original.root, place, protocol=original.protocol,
        **{k: binding[k] for k in ("unknown_event", "task_id", "wire_digest")},
        researcher_reference="test approval", dispatch_start="2026-12-11T18:00:00+08:00",
        dispatch_end="2026-12-14T09:00:00+08:00", max_replacements=2)
    run = experiment.open_run(place, protocol=original.protocol)
    return SimpleNamespace(original=original, run=run, authority=authority.manifest_digest,
                           before=journal.path.read_bytes(), rows=journal.rows, binding=binding,
                           new_source=new_source)


def test_set_replacement_preserves_prefix_counts_and_seals(replacement_case):
    case = replacement_case
    runner = MockResponses()
    with pytest.raises(ValueError, match="unknown result"):
        live_runner.run_model(case.run, runner, resume=True)
    with pytest.raises(ValueError, match="authority mismatch"):
        live_runner.run_model(case.run, runner, resume=True, before_dispatch=lambda: None,
                              replacement_digest="0" * 64)
    assert not runner.calls and Journal(case.run).path.read_bytes() == case.before
    with pytest.raises(ValueError, match="insufficient peak reserve"):
        journal = Journal(case.run)
        live_runner.run_model(case.run, runner, resume=True, journal=journal, replacement_digest=case.authority,
                              before_dispatch=api_smoke.formal_fee_guard(journal, Decimal("0.50")))
    assert not runner.calls and Journal(case.run).path.read_bytes() == case.before
    journal = Journal(case.run)
    seal = live_runner.run_model(case.run, runner, resume=True, journal=journal, replacement_digest=case.authority,
                                 before_dispatch=api_smoke.formal_fee_guard(journal, Decimal("7")))
    _, rows = live_runner.read_predictions(case.run, seal.manifest_digest)
    assert rows[:2] == case.rows and [r["task_digest"] for r in rows] == case.run.record["task_digests"]
    assert Journal(case.original).path.read_bytes() == case.before
    assert Journal(case.run).path.read_bytes().startswith(case.before)
    assert runner.calls[0][1] == case.binding["task_id"] + "-2"
    assert digest(runner.calls[0][0]) == case.binding["wire_digest"]
    summary = seal.manifest["summary"]
    assert summary["logical_requests"] == len(rows) and summary["physical_attempts"] == len(rows) + 1
    assert summary["transport_outcomes"]["replacement_dispatches"] == summary["transport_outcomes"]["unknown"] == 1
    assert summary["replacement"]["resume_source"] == case.new_source


@pytest.mark.parametrize("failure", [OutcomeUnknown, NotExecuted])
def test_set_replacement_second_attempt_is_terminal(replacement_case, failure):
    case = replacement_case
    sent = []

    class Failing:
        def send(self, request, request_id):
            sent.append(request_id)
            raise failure("second attempt failed")

    opts = {"resume": True, "before_dispatch": lambda: None, "replacement_digest": case.authority}
    with pytest.raises(failure):
        live_runner.run_model(case.run, Failing(), **opts)
    assert Journal(case.run).current == "replacement_stopped"
    with pytest.raises(ValueError, match="unknown result"):
        live_runner.run_model(case.run, Failing(), **opts)
    assert sent == [case.binding["task_id"] + "-2"]
    assert not (case.run.root / "seal").exists()


def test_set_replacement_receipt_replays_without_another_dispatch(replacement_case):
    case = replacement_case
    sent = MockResponses()
    opts = {"resume": True, "before_dispatch": lambda: None, "replacement_digest": case.authority}

    def interrupt(_task):
        raise RuntimeError("stopped after durable receipt")

    with pytest.raises(RuntimeError, match="durable receipt"):
        live_runner.run_model(case.run, sent, after_received=interrupt, **opts)
    assert Journal(case.run).current == "received"
    live_runner.run_model(case.run, sent, **opts)
    assert [r for _, r in sent.calls].count(case.binding["task_id"] + "-2") == 1
    assert Journal(case.run).attempts == len(case.run.tasks) + 1


def test_replacement_cap_across_distinct_unknown_tasks(replacement_case):
    case = replacement_case
    calls = []
    blocked_tasks = set()
    mock = MockResponses()

    class Interrupted:
        def send(self, request, request_id):
            calls.append(request_id)
            task, attempt = request_id.rsplit("-", 1)
            if attempt == "1" and task not in blocked_tasks:
                blocked_tasks.add(task)
                raise OutcomeUnknown("new task interrupted")
            return mock.send(request, request_id)

    def resume():
        journal = Journal(case.run)
        return live_runner.run_model(
            case.run, Interrupted(), resume=True, journal=journal, replacement_digest=case.authority,
            before_dispatch=api_smoke.formal_fee_guard(journal, Decimal("7")))

    for _ in range(2):
        with pytest.raises(OutcomeUnknown):
            resume()
    j = Journal(case.run)
    assert [b["completed_count"] for b in j.replacement_bindings] == [2, 3]
    assert j.outcomes["unknown"] == 3 and j.outcomes["replacement_dispatches"] == 2
    assert len(j.rows) == 4 and len({b["unknown_event"] for b in j.replacement_bindings}) == 2
    assert sum(call.endswith("-2") for call in calls) == 2
    attempted = calls[:]
    with pytest.raises(ValueError, match="authorization exhausted"):
        resume()
    assert calls == attempted
    assert not (case.run.root / "seal").exists()


def test_replacement_requires_enough_physical_attempts_for_suffix(replacement_case):
    from werewolf.tom_llm.responses_recovery import replacement_binding

    case = replacement_case
    journal = Journal(case.run)
    case.run.record["budget"]["physical_attempt_limit"] = len(case.run.tasks)
    with pytest.raises(ValueError, match="insufficient physical attempts"):
        replacement_binding(journal)
    assert journal.path.read_bytes() == case.before


@pytest.mark.parametrize("name", RUN_IDS)
def test_wire_contract_prompt_identity_and_seal(name, make_responses_run):
    make, prefixes = make_responses_run
    run = make(name)
    tasks = list(public_tasks(prefixes, condition="qwen3-raw", protocol=run.protocol))
    assert run.tasks == [{**task, "condition": name} for task in tasks]
    assert run.record["historical_task_sequence_digest"] == experiment.TEST_PROMPT_TASK_DIGESTS[run.protocol]
    assert all([t[k] for k in ROW_FIELDS] == [old[k] for k in ROW_FIELDS] for t, old in zip(run.tasks, tasks, strict=True))
    transport = MockResponses()
    seal = live_runner.run_model(run, transport)
    loaded = experiment.open_run(run.root, protocol=run.protocol, check_source=True)
    assert loaded.record == run.record and loaded.tasks == run.tasks
    with pytest.raises(ValueError, match="schema_version"):
        experiment.open_run(run.root, protocol=SET_PROTOCOL if run.protocol != SET_PROTOCOL else DISTRIBUTION_PROTOCOL)
    verified, predictions = live_runner.read_predictions(loaded, seal.manifest_digest)
    assert verified.manifest["summary"]["logical_requests"] == len(tasks)
    assert verified.manifest["summary"]["physical_attempts"] == len(tasks)
    assert verified.manifest["summary"]["cost_estimated_requests"] == len(tasks)
    for (request, _), task, row in zip(transport.calls, tasks, predictions, strict=True):
        assert set(request) == {"model", "input", "reasoning", "temperature", "max_output_tokens", "stream", "tools",
                                "tool_choice", "text"}
        assert request["input"] == task["messages"]
        assert request["reasoning"] == {"effort": "none"} and request["temperature"] == 0
        assert request["max_output_tokens"] == 512 and request["stream"] is False
        assert request["model"] == "deepseek-flash" and request["tools"] == [] and request["tool_choice"] == "none"
        assert request["text"]["format"]["type"] == "json_schema"
        evidence = row["request_evidence"]
        assert evidence["request_digest"] == digest(request) and evidence["prompt_digest"] == digest(task["messages"])
        assert evidence["schema_digest"] == digest(request["text"]["format"]["schema"])
        assert evidence["task_identity_digest"] == digest([task[k] for k in ROW_FIELDS])
        assert evidence["task_id"] == digest({**task, "condition": name})
        assert row["legal_output"] and row["parse_status"] == (EMPTY_SET if name == SET else POSITIVE)
        assert row["provider_response"]["reasoning_tokens"] == 0
        assert row["provider_response"]["documented_model_version"] == DEEPSEEK_DOCUMENTED_VERSION
        assert row["provider_response"]["estimated_cost_usd"] == {"off_peak": "0.00002259", "peak": "0.00004518"}
        assert row["provider_response"]["system_fingerprint"] is None and row["http_status"] == 200
    raw = (run.root / "requests.jsonl").read_bytes()
    (run.root / "requests.jsonl").write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="sealed journal changed"):
        live_runner.read_predictions(loaded, seal.manifest_digest)


def test_prompt_change_detected_before_run_creation(make_responses_run, monkeypatch):
    original = experiment.public_tasks

    def altered(*args, **kwargs):
        for task in original(*args, **kwargs):
            yield {**task, "messages": [task["messages"][0], {"role": "user", "content": "changed"}]}

    monkeypatch.setattr(experiment, "public_tasks", altered)
    with pytest.raises(ValueError, match="historical Prompt drift"):
        make_responses_run[0]()


@pytest.mark.parametrize("observer", range(7))
@pytest.mark.parametrize("name", RUN_IDS)
def test_schema_and_strict_parser_matrix(name, observer):
    spec = responses_spec(name)
    execution = spec.execution()
    own = f"player{observer + 1}"
    seats = target_seats(observer)
    task = {"game_id": "mock-game", "boundary_id": "mock-pre", "prefix_digest": "a"*64, "plan_digest": "b"*64,
            "observer": observer, "condition": name, "protocol": spec.protocol,
            "messages": [{"role": "system", "content": "mock"}, {"role": "user", "content": "mock"}]}
    schema = wire(task, spec, execution)["text"]["format"]["schema"]
    if name == SET:
        assert schema["required"] == ["suspects"] and schema["additionalProperties"] is False
        assert schema["properties"]["suspects"] == {
            "type": "array", "maxItems": 6, "uniqueItems": True, "items": {"type": "string", "enum": seats}}
        cases = [({"suspects": []}, EMPTY_SET), ({"suspects": seats}, FULL_SET),
                 ({"suspects": [seats[0]] * 2}, INVALID), ({"suspects": [own]}, INVALID),
                 ({"suspects": ["player8"]}, INVALID), ({"suspects": [], "extra": True}, INVALID)]
    else:
        weights = dict.fromkeys(seats, 0)
        exact = {**weights, seats[0]: 100}
        field = schema["properties"]["weights"]
        assert schema["required"] == ["weights"] and schema["additionalProperties"] is False
        assert field["required"] == seats and field["additionalProperties"] is False
        assert field["properties"] == dict.fromkeys(seats, {"type": "number", "minimum": 0, "maximum": 100})
        duplicate = '{"weights":' + json.dumps(weights)[:-1] + f',"{seats[0]}":1' + '}}'
        cases = [({"weights": exact}, POSITIVE), ({"weights": weights}, ZERO),
                 ({"weights": {**weights, seats[0]: 101}}, INVALID),
                 ({"weights": {**weights, seats[0]: -1}}, INVALID),
                 ({"weights": {**weights, seats[0]: float("nan")}}, INVALID),
                 ({"weights": {**weights, seats[0]: float("inf")}}, INVALID),
                 ({"weights": {s: 0 for s in seats[1:]}}, INVALID),
                 ({"weights": {**weights, own: 1}}, INVALID),
                 ({"weights": {**weights, "player8": 1}}, INVALID),
                 ({"weights": weights, "extra": True}, INVALID), (duplicate, INVALID)]
    for value, status in cases:
        body = receipt(response(value if isinstance(value, str) else json.dumps(value)))
        row = prediction_row(body["body"], task, spec, execution, 0.125, receipt=body)
        assert row["parse_status"] == status and row["legal_output"] == (status != INVALID)


@pytest.mark.parametrize("updates,reason", [
    ({"id": ""}, "response id"),
    ({"model": "other-model"}, "model/version"),
    ({"reasoning": {"effort": "high"}}, "execution evidence"),
    ({"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 1}}}, "reasoning tokens"),
    ({"output": []}, "message count"),
    ({"output": response("")["output"] * 2}, "message count"),
    ({"output": [{"type": "reasoning"}]}, "final assistant"),
    ({"text": {"format": {"type": "json_object"}}}, "schema echo mismatch"),
])
def test_rejects_conflicting_or_ambiguous_provider_evidence(updates, reason, make_responses_run):
    run = make_responses_run[0]()
    body = receipt(response('{"suspects":[]}', **updates))
    with pytest.raises(ValueError, match=reason):
        prediction_row(body["body"], run.tasks[0], run.spec, run.record["execution"], 0, receipt=body)


@pytest.mark.parametrize("truncated", [False, True])
def test_missing_telemetry_and_invalid_received_results(truncated, make_responses_run):
    run = make_responses_run[0]()
    updates = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}
    body = receipt(response('{"suspects":', usage=None, reasoning=None, **updates))
    row = prediction_row(body["body"], run.tasks[0], run.spec, run.record["execution"], 0, receipt=body)
    assert row["parse_status"] == INVALID
    assert row["prediction"]["failure_type"] == ("length" if truncated else "invalid_json")
    assert row["provider_response"]["estimated_cost_usd"] is None and row["provider_response"]["reasoning_tokens"] is None
    assert row["provider_response"]["native_usage"] is None and row["provider_response"]["reasoning"]["effort"] is None


def test_single_final_message_can_have_multiple_text_parts(make_responses_run):
    run = make_responses_run[0]()
    body = response("")
    body["output"][0]["content"] = [{"type": "output_text", "text": part} for part in ('{"suspects"', ':[]}')]
    reply = receipt(body)
    row = prediction_row(reply["body"], run.tasks[0], run.spec, run.record["execution"], 0, receipt=reply)
    assert row["parse_status"] == EMPTY_SET and row["final_text"] == '{"suspects":[]}'


def test_received_reparsed_after_interrupt_without_resend(make_responses_run):
    run = make_responses_run[0](DISTRIBUTION)
    initial = MockResponses(content="bad json")

    def interrupt(_):
        raise RuntimeError("interrupted after durable receipt")

    with pytest.raises(RuntimeError, match="interrupted"):
        live_runner.run_model(run, initial, after_received=interrupt)
    assert len(initial.calls) == 1 and Journal(run).current == "received"
    rest = MockResponses()
    seal = live_runner.run_model(run, rest, resume=True)
    assert len(rest.calls) == len(run.tasks) - 1
    assert seal.manifest["summary"]["physical_attempts"] == len(run.tasks)
    assert live_runner.read_predictions(run)[1][0]["prediction"]["failure_type"] == "invalid_json"


def test_duplicate_native_response_id_cannot_be_replayed_as_another_task(make_responses_run):
    run = make_responses_run[0]()

    class Duplicate:
        def send(self, request, request_id):
            return receipt(response('{"suspects":[]}'))

    with pytest.raises(ValueError, match="duplicate service reply identity"):
        live_runner.run_model(run, Duplicate())
    assert len(Journal(run).rows) == 1 and Journal(run).current == "received"
    resumed = MockResponses()
    with pytest.raises(ValueError, match="duplicate service reply identity"):
        live_runner.run_model(run, resumed, resume=True)
    assert not resumed.calls and not (run.root / "seal").exists()


@pytest.mark.parametrize("failure", ["429", "before_send", "timeout", "503", "schema_400"])
def test_transport_and_retry_ledger(failure, make_responses_run, monkeypatch):
    run = make_responses_run[0](extra_attempts=1)
    # 只把合成凭证交给假的 HTTPSConnection。
    fake_key = "mock-deepseek-credential"
    monkeypatch.setenv("DEEPSEEK_API_KEY", fake_key)
    calls = []

    class Connection:
        def __init__(self, host, **_):
            assert host == "api.deepseek.com"

        def connect(self):
            if failure == "before_send":
                raise ConnectionRefusedError()

        def request(self, method, path, *, body, headers):
            calls.append(body)
            assert method == "POST" and path == "/responses"
            assert headers["Authorization"] == f"Bearer {fake_key}"
            assert fake_key.encode() not in body

        def getresponse(self):
            if failure == "timeout":
                raise TimeoutError()
            status = {"429": 429, "503": 503, "schema_400": 400}[failure]
            error = {"error": {"message": fake_key if failure == "schema_400" else "synthetic"}}
            return SimpleNamespace(status=status, read=lambda _: canonical_json_bytes(error),
                                   getheader=lambda key: "2" if key == "retry-after" and status == 429 else None)

        def close(self):
            pass

    monkeypatch.setattr(live_runner.http.client, "HTTPSConnection", Connection)
    now = 1_000_000_000
    monkeypatch.setattr(live_runner.time, "time_ns", lambda: now)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        HttpsTransport(run.spec, credentials="/unused")
    retryable = failure in ("before_send", "429")
    with pytest.raises(NotExecuted if retryable else OutcomeUnknown):
        live_runner.run_model(run, HttpsTransport(run.spec))
    entries = [strict_json(line) for line in (run.root / "requests.jsonl").read_bytes().splitlines()]
    assert fake_key not in json.dumps(entries)
    assert len(calls) == (failure != "before_send")
    if calls:
        assert calls[0] == canonical_json_bytes(wire(run.tasks[0], run.spec, run.record["execution"]))
    assert Journal(run).summary()["physical_attempts"] == Journal(run).summary()["logical_requests"] == 1
    assert Journal(run).summary()["physical_dispatches_or_unknown"] == (failure != "before_send")
    mock = MockResponses()
    if not retryable:
        assert entries[-1]["kind"] == "unknown"
        if failure == "schema_400":
            assert entries[-1]["payload"]["credential_redacted"]
            assert "[REDACTED]" in entries[-1]["payload"]["body"]
        with pytest.raises(ValueError, match="no automatic resend"):
            live_runner.run_model(run, mock, resume=True)
        assert not mock.calls
        return
    if failure == "429":
        assert entries[-1]["payload"]["response_headers"]["retry-after"] == "2"
        assert entries[-1]["payload"]["http_status"] == 429
        with pytest.raises(ValueError, match="Retry-After"):
            live_runner.run_model(run, mock, resume=True)
        assert not mock.calls
        now += 2 * 10**9
    seal = live_runner.run_model(run, mock, resume=True)
    assert len(mock.calls) == len(run.tasks)
    assert seal.manifest["summary"]["physical_attempts"] == len(run.tasks) + 1
    assert seal.manifest["summary"]["logical_requests"] == len(run.tasks)


def test_physical_attempt_budget_is_independent(make_responses_run):
    run = make_responses_run[0]()

    class FailsBeforeSend:
        def send(self, request, request_id):
            raise NotExecuted("synthetic")

    with pytest.raises(NotExecuted):
        live_runner.run_model(run, FailsBeforeSend())
    mock = MockResponses()
    with pytest.raises(ValueError, match="physical attempt limit"):
        live_runner.run_model(run, mock, resume=True)
    assert len(mock.calls) == len(run.tasks) - 1
    assert Journal(run).summary()["physical_attempts"] == len(run.tasks)
    assert not (run.root / "seal").exists()


def test_configuration_routes_both_protocols_and_blocks_live(tmp_path, make_responses_run, monkeypatch):
    make, _ = make_responses_run
    run = make(SET)
    cfg = {"output_root": str(tmp_path), "scope": experiment.TEST_SCOPE, "cloud_runs": [
        responses_spec(name).record() for name in RUN_IDS], "split": "/mock/split", "collection": "/mock/collection",
        "checkpoint": "/mock/checkpoint", "report_runs": list(RUN_IDS)}
    path = tmp_path / "mock.json"
    path.write_bytes(canonical_json_bytes(cfg))
    validated = operations.load_config(path)
    assert operations.configured_run(validated, SET).record == run.record
    assert operations.cloud_spec(validated, DISTRIBUTION).protocol == DISTRIBUTION_PROTOCOL
    monkeypatch.setattr(operations, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(ValueError, match="explicit positive --max-fee-usd"):
        operations.execute(validated, SimpleNamespace(execute_live=True, run_id=SET))
    def reject(_):
        raise ValueError("separate JSON Schema qualification")
    monkeypatch.setattr(api_smoke, "verify_formal_qualification", reject)
    with pytest.raises(ValueError, match="separate JSON Schema qualification"):
        operations.execute(validated, SimpleNamespace(execute_live=True, run_id=SET, max_fee_usd="1"))
    assert Journal(run).attempts == 0


@pytest.mark.parametrize("name", RUN_IDS)
def test_qualified_execution_uses_public_test_scope_and_frozen_protocol(name, make_responses_run, development,
                                                                tmp_path, monkeypatch):
    run = make_responses_run[0](name)
    run = replace(run, record={**run.record, "mode": "live"})
    cfg = {"output_root": tmp_path, "scope": experiment.TEST_SCOPE, "cloud_runs": [run.spec.record()],
           "split": development.kwargs["split_path"], "collection": development.collection,
           "checkpoint": tmp_path / "must-not-open"}
    monkeypatch.setattr(operations, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(operations, "configured_run", lambda *a, **kw: run)
    verified = []
    monkeypatch.setattr(api_smoke, "verify_formal_qualification", verified.append)
    transport = MockResponses(content='{"invalid": true}')
    send = transport.send
    def receive(request, request_id):
        raw = send(request, request_id)
        if len(transport.calls) == 1:
            body = strict_json(raw["body"])
            body.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
            return receipt(body)
        return raw
    transport.send = receive
    monkeypatch.setattr(api_smoke, "_credential_transports", lambda p, specs: ({name: transport}, {}))

    seal = operations.execute(cfg, SimpleNamespace(execute_live=True, run_id=name, max_fee_usd="1", resume=False))
    journal = Journal(run)
    assert verified == [run.spec]
    assert len(transport.calls) == len(run.tasks) == len(journal.rows)
    assert all(row["parse_status"] == INVALID for row in journal.rows)
    assert journal.rows[0]["prediction"]["failure_type"] == "length"
    assert seal.manifest["scope"] == experiment.TEST_SCOPE


def test_formal_fee_guard_reserves_for_new_and_unmetered_requests():
    reserve = api_smoke._peak_cost(api_smoke.CONTEXT_LENGTH, api_smoke.MAX_OUTPUT)
    journal = SimpleNamespace(rows=[])
    before = api_smoke.formal_fee_guard(journal, reserve + Decimal("0.0001"))
    before()
    journal.rows.append({"usage": {"input_tokens": 100, "output_tokens": 20}})
    before()
    before()
    journal.rows.append({"usage": {}})
    with pytest.raises(ValueError, match="insufficient peak reserve"):
        before()


@pytest.mark.parametrize("fault", [None, "schema", "thinking", "source", "seal"])
def test_formal_qualification_binds_seal_and_response_evidence(fault, monkeypatch):
    spec = api_smoke._specs()["set"]
    contract, seal = api_smoke.QUALIFIED_SMOKE["set"]
    historical = {"source_revision": api_smoke.QUALIFIED_SMOKE_SOURCE}
    row = {"legal_output": True, "http_status": 200, "provider_response": {
        "status": "completed", "reasoning": {"effort": "none"},
        "reasoning_tokens": 1 if fault == "thinking" else 0,
        "text_format": {"type": "json_object" if fault == "schema" else "json_schema"},
    }}
    run = SimpleNamespace(artifact=SimpleNamespace(manifest_digest=contract), spec=spec,
                          record={"mode": "live", "source": {} if fault == "source" else historical})
    def open_smoke(path, **options):
        assert path == api_smoke.SMOKE_ROOT / "set"
        assert options == dict(protocol=spec.protocol, api_smoke=True, check_source=False)
        return run
    def read(current, expected):
        assert current is run and expected == seal
        if fault == "seal":
            raise ValueError("prediction seal identity drift")
        return None, [row] * 7
    monkeypatch.setattr(api_smoke, "open_run", open_smoke)
    monkeypatch.setattr(api_smoke, "committed_source", lambda sha: historical)
    monkeypatch.setattr(api_smoke, "read_predictions", read)
    if fault:
        with pytest.raises(ValueError, match="qualification|seal identity drift"):
            api_smoke.verify_formal_qualification(spec)
    else:
        api_smoke.verify_formal_qualification(spec)
