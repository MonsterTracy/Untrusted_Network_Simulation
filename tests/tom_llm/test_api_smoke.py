"""核验合成 Smoke 的凭证、双合同、预算和离线恢复。"""

from decimal import Decimal
import http.client
import json
import os
import sys
from types import SimpleNamespace

import pytest

from tests.tom_llm.test_deepseek_responses import MockResponses, receipt, response
from werewolf.artifact_io import ArtifactValidationError, canonical_json_bytes, publish_artifact
from werewolf.tom_llm import api_smoke, experiment, live_runner, operations
from werewolf.tom_llm.common import digest, strict_json
from werewolf.tom_llm.model_spec import wire
from werewolf.tom_llm.output import EMPTY_SET, INVALID, NONEMPTY_SET, POSITIVE, ZERO
from werewolf.tom_llm.prompt import target_seats

KEY = "mock-api-smoke-test-credential"
INCOMPLETE_HALT = "DeepSeek Responses status=incomplete; API Smoke batch halted; no further dispatch"


@pytest.fixture
def credentials(tmp_path, monkeypatch):
    monkeypatch.delenv(api_smoke.CREDENTIAL_ENV, raising=False)
    monkeypatch.delenv("OTHER_API_KEY", raising=False)
    path = tmp_path / "credentials" / "providers.env"
    path.parent.mkdir(mode=0o700)
    path.write_text(f"export DEEPSEEK_API_KEY='{KEY}' # fixture\nOTHER_API_KEY=ignored\n", encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture
def smoke_root(credentials, tmp_path):
    root = tmp_path / "api-smoke"
    api_smoke.prepare_smoke(root, credential_path=credentials, mode="mock")
    return root


def test_credential_loading_is_scoped_and_precedes_subprocess(credentials, monkeypatch):
    original_transport = api_smoke.HttpsTransport
    original_subprocess = api_smoke.subprocess.run
    constructed = []

    def transport(spec):
        assert os.environ[api_smoke.CREDENTIAL_ENV] == KEY and "OTHER_API_KEY" not in os.environ
        constructed.append(spec.key)
        return original_transport(spec)

    def child(*args, **kwargs):
        assert api_smoke.CREDENTIAL_ENV not in kwargs["env"] and api_smoke.CREDENTIAL_ENV not in os.environ
        return original_subprocess(*args, **kwargs)

    monkeypatch.setattr(api_smoke, "HttpsTransport", transport)
    monkeypatch.setattr(api_smoke.subprocess, "run", child)
    transports, evidence = api_smoke._credential_transports(credentials, api_smoke._specs())
    assert set(transports) == set(api_smoke.CONDITIONS)
    assert constructed == list(api_smoke.CONDITIONS.values())
    assert evidence == {"credential_visible_during_initialization": True, "https_transports_constructed": 2,
                        "process_environment_restored": True, "credential_visible_in_verification_subprocess": False}
    assert KEY not in json.dumps(evidence)


@pytest.mark.parametrize("fault,message", [
    ("permissions", "mode 600"), ("parent_permissions", "mode 700"), ("owner", "executor ownership"),
    ("missing_file", "cannot open protected"), ("missing_binding", "missing from protected"),
    ("duplicate", "duplicate or invalid"), ("empty", "duplicate or invalid"), ("shell", "duplicate or invalid"),
    ("symlink", "without traversal/symlinks"), ("symlink_parent", "without traversal/symlinks"),
])
def test_rejects_bad_credential_before_preparing_either_contract(fault, message, credentials, tmp_path, monkeypatch):
    marker = tmp_path / "must-not-be-created"
    if fault == "permissions":
        credentials.chmod(0o644)
    elif fault == "parent_permissions":
        credentials.parent.chmod(0o755)
    elif fault == "owner":
        monkeypatch.setattr(api_smoke.os, "getuid", lambda: credentials.stat().st_uid + 1)
    elif fault == "missing_file":
        credentials.unlink()
    elif fault == "missing_binding":
        credentials.write_text("# DEEPSEEK_API_KEY=ignored\n")
    elif fault == "duplicate":
        credentials.write_text(f"DEEPSEEK_API_KEY={KEY}\nDEEPSEEK_API_KEY={KEY}\n")
    elif fault == "empty":
        credentials.write_text("DEEPSEEK_API_KEY=''\n")
    elif fault == "shell":
        credentials.write_text(f"DEEPSEEK_API_KEY=$(touch {marker})\n")
    elif fault == "symlink":
        actual = credentials.rename(credentials.with_name("actual.env"))
        credentials.symlink_to(actual)
    elif fault == "symlink_parent":
        original = credentials.parent
        original.symlink_to(original.rename(original.with_name("actual")), target_is_directory=True)

    root = tmp_path / "api-smoke"
    with pytest.raises(ValueError, match=message) as exc:
        api_smoke.prepare_smoke(root, credential_path=credentials, mode="mock")
    assert KEY not in str(exc.value)
    assert not root.exists() and not marker.exists() and api_smoke.CREDENTIAL_ENV not in os.environ


def test_credential_environment_restored_after_transport_failure(credentials, monkeypatch):
    monkeypatch.setenv(api_smoke.CREDENTIAL_ENV, "previous-fixture")

    def fail(_spec):
        raise ValueError("synthetic constructor failure")

    monkeypatch.setattr(api_smoke, "HttpsTransport", fail)
    with pytest.raises(ValueError, match="constructor failure"):
        api_smoke._credential_transports(credentials, api_smoke._specs())
    assert os.environ[api_smoke.CREDENTIAL_ENV] == "previous-fixture"


def test_two_contracts_bind_same_pre_and_each_observer_to_frozen_wire(smoke_root, credentials):
    audit = api_smoke.readback(smoke_root)
    assert audit["scope"] == "api_smoke" and audit["real_dispatch_enabled"] is False
    assert audit["live_schema_acceptance"] is None and audit["live_schema_constraint_enforcement"] is None
    assert audit["runs"]["set"]["contract_digest"] != audit["runs"]["distribution"]["contract_digest"]
    assert audit["runs"]["set"]["row_identity_digest"] == audit["runs"]["distribution"]["row_identity_digest"]
    assert api_smoke.prepare_smoke(smoke_root, credential_path=credentials, mode="mock") == audit
    runs = api_smoke._open_pair(smoke_root)
    for arm, run in runs.items():
        summary = audit["runs"][arm]
        assert run.record["budget"]["request_limit"] == run.record["budget"]["physical_attempt_limit"] == 7
        assert run.record["budget"]["max_output_tokens_total"] == 7 * 512
        assert list(run.root.glob("journal/*")) == [] and summary["seal_digest"] is None
        assert [task["observer"] for task in run.tasks] == list(range(7))
        assert run.record["population"]["observer_ids"] == [f"player{i}" for i in range(1, 8)]
        assert all(task["game_id"] == "synthetic-api-smoke" for task in run.tasks)
        requests = [wire(task, run.spec, run.record["execution"]) for task in run.tasks]
        assert digest([digest(request) for request in requests]) == summary["wire_digest"]
        assert digest([digest(request["input"]) for request in requests]) == summary["prompt_digest"]
        assert digest([digest(request["text"]["format"]["schema"]) for request in requests]) == summary["schema_digest"]
        for i, request in enumerate(requests):
            assert request["reasoning"] == {"effort": "none"} and request["temperature"] == 0
            assert request["max_output_tokens"] == 512 and request["stream"] is False
            assert request["tools"] == [] and request["tool_choice"] == "none"
            assert request["text"]["format"]["type"] == "json_schema"
            properties = request["text"]["format"]["schema"]["properties"]
            if arm == "set":
                assert properties["suspects"]["items"]["enum"] == target_seats(i)
            else:
                assert properties["weights"]["required"] == target_seats(i)
        assert KEY.encode() not in (run.root / "contract" / "record.json").read_bytes()
        with pytest.raises(ValueError, match="independent readback entry"):
            experiment.open_run(run.root, protocol=run.protocol)
    with pytest.raises(ValueError, match="independent readback entry"):
        experiment.open_run(smoke_root / "set", protocol=runs["set"].protocol, api_smoke=True, with_tasks=False)


def test_contract_readback_rejects_resealed_budget_drift(smoke_root, tmp_path):
    run = api_smoke._open_pair(smoke_root)["set"]
    altered = {**run.record, "budget": {**run.record["budget"], "physical_attempt_limit": 8}}
    destination = tmp_path / "altered" / "set"
    manifest = {k: run.artifact.manifest[k] for k in ("artifact_type", "schema_version", "scope")}
    publish_artifact(destination / "contract", manifest_fields={**manifest, "record_digest": digest(altered)}, files={
        "record.json": canonical_json_bytes(altered),
        "requests.jsonl": (run.root / "contract" / "requests.jsonl").read_bytes(),
    })
    with pytest.raises(ValueError, match="contract or synthetic task identity drift"):
        experiment.open_run(destination, protocol=run.protocol, api_smoke=True)


class VariedResponses(MockResponses):
    def send(self, request, request_id):
        for_set = "suspects" in request["text"]["format"]["schema"]["properties"]
        fields = request["text"]["format"]["schema"]["properties"]
        position = len(self.calls)
        if for_set:
            seats = fields["suspects"]["items"]["enum"]
            suspects = ([], [seats[0]], seats[:3], [seats[0], seats[0]])[position % 4]
            self.content = json.dumps({"suspects": suspects})
        else:
            seats = fields["weights"]["required"]
            weights = ([0] * 6, [0, 100, 0, 0, 0, 0], [12.5, 50, 0, 0, 0, 0])[position % 3]
            self.content = json.dumps({"weights": dict(zip(seats, weights, strict=True))})
        return super().send(request, request_id)


class IncompleteResponses(MockResponses):
    def __init__(self, position, reason):
        super().__init__()
        self.position = position
        self.reason = reason
        self.incomplete_receipt = None

    def send(self, request, request_id):
        reply = super().send(request, request_id)
        if len(self.calls) != self.position:
            return reply
        native = strict_json(reply["body"])
        native.update(status="incomplete", incomplete_details={"reason": self.reason})
        native["output"][0]["status"] = "incomplete"
        self.incomplete_receipt = receipt(native)
        return self.incomplete_receipt


def assert_incomplete_retained(run, transport, *, parsed=True):
    journal = live_runner.Journal(run)
    events = [strict_json(line) for line in journal.path.read_bytes().splitlines()]
    original = transport.incomplete_receipt["body"]
    payload = next(event["payload"] for event in events
                   if event["kind"] == "received" and event["payload"]["body"] == original)
    assert payload["http_status"] == 200
    native = strict_json(payload["body"])
    assert native["id"] == transport.calls[transport.position - 1][1]
    assert native["status"] == "incomplete" and native["incomplete_details"]["reason"] == transport.reason
    if parsed:
        row = journal.rows[transport.position - 1]
        assert row["reply_id"] == native["id"] and row["provider_response"]["status"] == "incomplete"
        assert row["parse_status"] == INVALID and row["legal_output"] is False
        assert row["prediction"]["probability"] is None
    else:
        assert journal.current == "received" and journal.received["body"] == original
        assert len(journal.rows) == transport.position - 1
    return journal


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
@pytest.mark.parametrize("arm, position, expected", [
    ("set", 1, (1, 0)),
    ("distribution", 1, (7, 1)),
    ("set", 3, (3, 0)),
    ("distribution", 3, (7, 3)),
    ("set", 2, (2, 0)),
    ("distribution", 7, (7, 7)),
])
def test_incomplete_halts_live_dispatch_loop_and_resume(smoke_root, arm, position, expected, reason):
    stopped = IncompleteResponses(position, reason)
    transports = {name: stopped if name == arm else MockResponses() for name in api_smoke.CONDITIONS}
    with pytest.raises(ValueError, match=INCOMPLETE_HALT):
        api_smoke.run_mock_smoke(smoke_root, transports)
    assert (len(transports["set"].calls), len(transports["distribution"].calls)) == expected

    runs = api_smoke._open_pair(smoke_root)
    journal = assert_incomplete_retained(runs[arm], stopped)
    assert journal.attempts == len(journal.rows) == position
    assert all(row["provider_response"]["status"] == "completed" for row in journal.rows[:-1])
    before = api_smoke.readback(smoke_root)
    assert before["runs"][arm]["seal_digest"] is None
    assert (before["runs"]["set"]["seal_digest"] is not None) == (arm == "distribution")

    resumed = {name: MockResponses() for name in api_smoke.CONDITIONS}
    for _ in range(2):
        with pytest.raises(ValueError, match=INCOMPLETE_HALT):
            api_smoke.run_mock_smoke(smoke_root, resumed, resume=True)
    assert all(not transport.calls for transport in resumed.values())
    assert api_smoke.readback(smoke_root) == before


def _stop_fixture(_task):
    raise RuntimeError("fixture stopped after durable event")


@pytest.mark.parametrize("arm", ["set", "distribution"])
def test_resume_recovers_both_arms_before_dispatching_past_incomplete(smoke_root, arm):
    runs = api_smoke._open_pair(smoke_root)
    if arm == "distribution":
        with pytest.raises(RuntimeError, match="fixture stopped"):
            live_runner.run_model(runs["set"], MockResponses(), before_dispatch=lambda: None,
                                  after_completed=_stop_fixture)
    incomplete = IncompleteResponses(1, "max_output_tokens")
    with pytest.raises(RuntimeError, match="fixture stopped"):
        live_runner.run_model(runs[arm], incomplete, before_dispatch=lambda: None, after_received=_stop_fixture)
    pending = assert_incomplete_retained(runs[arm], incomplete, parsed=False)
    assert pending.attempts == 1 and pending.sequence == 2

    resumed = {name: MockResponses() for name in runs}
    for _ in range(2):
        with pytest.raises(ValueError, match=INCOMPLETE_HALT):
            api_smoke.run_mock_smoke(smoke_root, resumed, resume=True)
    assert all(not transport.calls for transport in resumed.values())
    recovered = assert_incomplete_retained(runs[arm], incomplete)
    assert recovered.attempts == len(recovered.rows) == 1 and recovered.sequence == 3
    assert not (runs[arm].root / "seal").exists()
    if arm == "distribution":
        assert live_runner.Journal(runs["set"]).attempts == 1


@pytest.mark.parametrize("already_sealed", [False, True])
def test_distribution_history_blocks_unfinished_set(smoke_root, already_sealed):
    runs = api_smoke._open_pair(smoke_root)
    with pytest.raises(RuntimeError, match="fixture stopped"):
        live_runner.run_model(runs["set"], MockResponses(), before_dispatch=lambda: None,
                              after_completed=_stop_fixture)
    incomplete = IncompleteResponses(1, "content_filter")
    # 用共有 Runner 模拟旧 Smoke 写出的历史记录及已封存结果。
    if already_sealed:
        seal = live_runner.run_model(runs["distribution"], incomplete, before_dispatch=lambda: None)
    else:
        with pytest.raises(RuntimeError, match="fixture stopped"):
            live_runner.run_model(runs["distribution"], incomplete, before_dispatch=lambda: None,
                                  after_completed=_stop_fixture)
    before = api_smoke.readback(smoke_root)
    if already_sealed:
        assert before["runs"]["distribution"]["seal_digest"] == seal.manifest_digest
    assert_incomplete_retained(runs["distribution"], incomplete)
    resumed = {name: MockResponses() for name in runs}
    with pytest.raises(ValueError, match=INCOMPLETE_HALT):
        api_smoke.run_mock_smoke(smoke_root, resumed, resume=True)
    assert all(not transport.calls for transport in resumed.values())
    assert api_smoke.readback(smoke_root) == before


def test_existing_distribution_seal_is_verified_before_any_dispatch(smoke_root):
    runs = api_smoke._open_pair(smoke_root)
    seal = live_runner.run_model(runs["distribution"], MockResponses(), before_dispatch=lambda: None)
    predictions = seal.path / "predictions.jsonl"
    predictions.write_bytes(predictions.read_bytes() + b"\n")

    resumed = {name: MockResponses() for name in runs}
    with pytest.raises(ArtifactValidationError):
        api_smoke.run_mock_smoke(smoke_root, resumed, resume=True)
    assert all(not transport.calls for transport in resumed.values())
    assert live_runner.Journal(runs["set"]).attempts == 0


@pytest.mark.parametrize("arm, expected", [("set", (1, 0)), ("distribution", (7, 1))])
def test_unknown_incomplete_reason_halts_and_keeps_the_undecoded_receipt(smoke_root, arm, expected):
    incomplete = IncompleteResponses(1, "provider-specific-reason")
    transports = {name: incomplete if name == arm else MockResponses() for name in api_smoke.CONDITIONS}
    with pytest.raises(ValueError, match=INCOMPLETE_HALT):
        api_smoke.run_mock_smoke(smoke_root, transports)
    assert (len(transports["set"].calls), len(transports["distribution"].calls)) == expected
    run = api_smoke._open_pair(smoke_root)[arm]
    retained = assert_incomplete_retained(run, incomplete, parsed=False)
    assert retained.attempts == 1 and retained.sequence == 2
    before = retained.path.read_bytes()
    resumed = {name: MockResponses() for name in transports}
    for _ in range(2):
        with pytest.raises(ValueError, match=INCOMPLETE_HALT):
            api_smoke.run_mock_smoke(smoke_root, resumed, resume=True)
    assert all(not transport.calls for transport in resumed.values())
    assert retained.path.read_bytes() == before and not (run.root / "seal").exists()


def test_mock_200_parser_journal_and_seal_full_readback(smoke_root):
    transports = {arm: VariedResponses() for arm in api_smoke.CONDITIONS}
    result = api_smoke.run_mock_smoke(smoke_root, transports)
    assert {arm: len(item.calls) for arm, item in transports.items()} == {"set": 7, "distribution": 7}
    for arm, run in api_smoke._open_pair(smoke_root).items():
        report = result["runs"][arm]
        journal = live_runner.Journal(run)
        assert journal.path == run.root / "journal" / "requests.jsonl"
        assert report["journal"]["logical_requests"] == report["journal"]["physical_attempts"] == 7
        seal, rows = live_runner.read_predictions(run, report["seal_digest"])
        assert len(rows) == journal.summary()["completed_requests"] == 7 and seal.manifest["mode"] == "mock"
        assert len({row["reply_id"] for row in rows}) == 7
        assert all(row["response_body_sha256"] and row["http_status"] == 200 for row in rows)
        if arm == "set":
            assert [row["parse_status"] for row in rows[:4]] == [EMPTY_SET, NONEMPTY_SET, NONEMPTY_SET, INVALID]
        else:
            assert [row["parse_status"] for row in rows[:3]] == [ZERO, POSITIVE, POSITIVE]
            assert rows[0]["prediction"]["probability"][0] == 0
            assert rows[0]["prediction"]["probability"][1] == pytest.approx(1/6)
    assert api_smoke.run_mock_smoke(smoke_root, transports, resume=True) == result
    assert all(len(transport.calls) == 7 for transport in transports.values())
    journal.path.write_bytes(journal.path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sealed journal changed|journal"):
        api_smoke.readback(smoke_root)


@pytest.mark.parametrize("kind,status,expected", [
    ("rate_limit", 429, "not_executed"), ("server_error", 503, "unknown"),
    ("schema_rejection", 400, "unknown"), ("before_connect", None, "not_executed"),
    ("after_send", None, "unknown"), ("partial", 200, "unknown"),
])
def test_transport_fault_saves_evidence_and_freezes_pair(smoke_root, kind, status, expected, monkeypatch):
    calls = []

    class FakeConnection:
        def __init__(self, host, **_):
            assert host == "api.deepseek.com"

        def connect(self):
            if kind == "before_connect":
                raise ConnectionRefusedError()

        def request(self, *_args, **_kwargs):
            calls.append("wire")

        def getresponse(self):
            if kind == "after_send":
                raise TimeoutError()
            return SimpleNamespace(status=status, read=self.read,
                                   getheader=lambda name: "10" if status == 429 and name == "retry-after" else None)

        def read(self, _limit):
            if kind == "partial":
                raise http.client.IncompleteRead(b'{"output":')
            return b'{"error":{"message":"synthetic"}}'

        def close(self):
            pass

    monkeypatch.setattr(live_runner.http.client, "HTTPSConnection", FakeConnection)
    monkeypatch.setenv(api_smoke.CREDENTIAL_ENV, KEY)
    run = api_smoke._open_pair(smoke_root)["set"]
    service = live_runner.HttpsTransport(run.spec)
    unused = MockResponses()
    mock = {"set": SimpleNamespace(send=service.send), "distribution": unused}
    error = live_runner.NotExecuted if expected == "not_executed" else live_runner.OutcomeUnknown
    with pytest.raises(error):
        api_smoke.run_mock_smoke(smoke_root, mock)
    journal = live_runner.Journal(run)
    assert journal.current == expected and journal.attempts == 1 and not journal.rows
    last = strict_json(journal.path.read_bytes().splitlines()[-1])
    assert last["payload"].get("http_status") == status
    schema_evidence = api_smoke.readback(smoke_root)["runs"]["set"]["schema_evidence"]
    assert schema_evidence["complete_http_200_receipts"] == schema_evidence["legal_outputs"] == 0
    assert schema_evidence["transport_failure"]["http_status"] == status
    assert schema_evidence["server_constraint_enforcement_verified"] is None
    if kind == "partial":
        assert last["payload"]["body_incomplete"] and last["payload"]["body"] == '{"output":'
    if kind == "rate_limit":
        assert last["payload"]["response_headers"]["retry-after"] == "10"
    assert not unused.calls and len(calls) == (0 if kind == "before_connect" else 1)
    with pytest.raises(ValueError, match="no resend"):
        api_smoke.run_mock_smoke(smoke_root, mock, resume=True)
    if expected == "not_executed":
        with pytest.raises(ValueError, match="one attempt per task"):
            live_runner.run_model(run, unused, resume=True, before_dispatch=lambda: None)
    assert not unused.calls and not (run.root / "seal").exists()


def test_receipt_recovered_offline_and_never_redispatched(smoke_root):
    first = MockResponses()
    unused = MockResponses()

    def interrupt(_):
        raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        api_smoke.run_mock_smoke(smoke_root, {"set": first, "distribution": unused}, after_received=interrupt)
    run = api_smoke._open_pair(smoke_root)["set"]
    journal = live_runner.Journal(run)
    assert journal.current == "received" and journal.attempts == len(first.calls) == 1
    acquired_id = first.calls[0][1]
    rest = {arm: MockResponses() for arm in api_smoke.CONDITIONS}
    result = api_smoke.run_mock_smoke(smoke_root, rest, resume=True)
    assert len(rest["set"].calls) == 6 and len(rest["distribution"].calls) == 7
    assert live_runner.read_predictions(run, result["runs"]["set"]["seal_digest"])[1][0]["reply_id"] == acquired_id


def test_duplicate_response_id_is_terminal_for_seal(smoke_root):
    class Duplicate:
        def send(self, _request, _request_id):
            return receipt(response('{"suspects":[]}'))

    with pytest.raises(ValueError, match="duplicate service reply identity"):
        api_smoke.run_mock_smoke(smoke_root, {"set": Duplicate(), "distribution": MockResponses()})
    run = api_smoke._open_pair(smoke_root)["set"]
    assert live_runner.Journal(run).current == "received"
    retry = {arm: MockResponses() for arm in api_smoke.CONDITIONS}
    with pytest.raises(ValueError, match="duplicate service reply identity"):
        api_smoke.run_mock_smoke(smoke_root, retry, resume=True)
    assert all(not transport.calls for transport in retry.values())


def test_checks_shared_fee_before_writing_dispatch(smoke_root):
    class Expensive:
        calls = 0

        def send(self, _request, request_id):
            self.calls += 1
            return receipt(response('{"suspects":[]}', reply_id=request_id,
                                    usage={"input_tokens": 900_000, "output_tokens": 512, "total_tokens": 900_512}))

    expense, other = Expensive(), MockResponses()
    with pytest.raises(ValueError, match="insufficient peak reserve"):
        api_smoke.run_mock_smoke(smoke_root, {"set": expense, "distribution": other})
    state = api_smoke.readback(smoke_root)
    assert expense.calls == state["runs"]["set"]["journal"]["physical_attempts"] == 3
    assert Decimal(state["observed_peak_upper_usd"]) < Decimal("1.00") and not other.calls


def test_rejects_planned_fee_overrun_before_writing_contracts(credentials, tmp_path, monkeypatch):
    monkeypatch.setattr(api_smoke, "FEE_LIMIT", Decimal("0.01"))
    root = tmp_path / "fee-rejected"
    with pytest.raises(ValueError, match="planned cost exceeds shared fee limit"):
        api_smoke.prepare_smoke(root, credential_path=credentials, mode="mock")
    assert not root.exists()


def test_fee_ledger_counts_both_arms(smoke_root):
    class Metered(MockResponses):
        def send(self, request, request_id):
            raw = super().send(request, request_id)
            decoded = strict_json(raw["body"])
            decoded["usage"] = {"input_tokens": 300_000, "output_tokens": 512, "total_tokens": 300_512}
            return receipt(decoded)

    set_transport, distribution = Metered(), Metered()
    with pytest.raises(ValueError, match="insufficient peak reserve"):
        api_smoke.run_mock_smoke(smoke_root, {"set": set_transport, "distribution": distribution})
    assert len(set_transport.calls) == 7 and len(distribution.calls) == 1
    audit = api_smoke.readback(smoke_root)
    assert audit["runs"]["set"]["seal_digest"] and audit["runs"]["distribution"]["seal_digest"] is None
    assert Decimal(audit["observed_peak_upper_usd"]) == Decimal("0.7249152")


def test_real_contract_and_independent_test_live_gates_are_separate(credentials, tmp_path, monkeypatch):
    def no_network(*_args, **_kwargs):
        pytest.fail("offline tests must never open an HTTPS connection")

    monkeypatch.setattr(live_runner.http.client, "HTTPSConnection", no_network)
    active = api_smoke.source_identity()
    monkeypatch.setattr(api_smoke, "source_identity", lambda: {**active, "source_inventory_clean": True})
    root = tmp_path / "fixed-output"
    monkeypatch.setattr(api_smoke, "SMOKE_ROOT", root)
    monkeypatch.setattr(api_smoke, "CREDENTIALS", credentials)
    assert operations.dispatch(SimpleNamespace(operation="api-smoke", smoke_action="preflight", credentials=None))[
        "credential_visible_during_initialization"]
    assert not root.exists()
    with pytest.raises(ValueError, match="separate live and Mock"):
        api_smoke.prepare_smoke(root, credential_path=credentials, mode="mock")
    assert operations.dispatch(SimpleNamespace(operation="api-smoke", smoke_action="prepare", credentials=None))[
        "real_dispatch_enabled"] is False
    runs = api_smoke._open_pair(root)
    assert {run.record["mode"] for run in runs.values()} == {"live"}
    spec = runs["set"].spec
    with pytest.raises(ValueError, match="separate authorization"):
        live_runner.run_model(runs["set"], MockResponses(), before_dispatch=lambda: None)
    with pytest.raises(ValueError, match="Mock contracts"):
        api_smoke.run_mock_smoke(root, {arm: MockResponses() for arm in runs})
    with pytest.raises(ValueError, match="explicit --execute-live"):
        operations.dispatch(SimpleNamespace(operation="api-smoke", smoke_action="run", credentials=None,
                                            execute_live=False, resume=False))
    monkeypatch.setattr(operations, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(ValueError, match="JSON Schema qualification identity drift"):
        operations.execute({"cloud_runs": [spec.record()]},
                           SimpleNamespace(execute_live=True, run_id=spec.key, max_fee_usd="1"))
    assert all(live_runner.Journal(run).attempts == 0 for run in runs.values())


def test_explicit_live_entry_reuses_prepared_contracts_through_mock_https(credentials, tmp_path, monkeypatch):
    source = {**api_smoke.source_identity(), "source_inventory_clean": True}
    for module in (api_smoke, live_runner):
        monkeypatch.setattr(module, "source_identity", lambda: source)
    monkeypatch.setattr(api_smoke, "SMOKE_ROOT", tmp_path / "fixed-output")
    monkeypatch.setattr(api_smoke, "CREDENTIALS", credentials)
    mock = MockResponses()

    class FakeConnection:
        def __init__(self, hostname, **_):
            assert hostname == "api.deepseek.com"

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/responses"
            assert headers["Authorization"] == f"Bearer {KEY}"
            assert KEY.encode() not in body and api_smoke.CREDENTIAL_ENV not in os.environ
            self.response = mock.send(strict_json(body), f"mock-live-{len(mock.calls)}")

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda _: self.response["body"].encode(),
                                   getheader=lambda _: None)

        def close(self):
            pass

    monkeypatch.setattr(live_runner.http.client, "HTTPSConnection", FakeConnection)
    monkeypatch.setattr(api_smoke, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    before = api_smoke.prepare_smoke()
    observed = operations.dispatch(SimpleNamespace(operation="api-smoke", smoke_action="run", credentials=None,
                                                  execute_live=True, resume=False))
    assert len(mock.calls) == 14
    assert observed["live_schema_acceptance"] is True and observed["live_schema_constraint_enforcement"] is None
    assert all(observed["runs"][arm]["contract_digest"] == run["contract_digest"] and
               observed["runs"][arm]["schema_evidence"]["legal_outputs"] == 7
               for arm, run in before["runs"].items())
    assert api_smoke.run_live_smoke(execute_live=True, resume=True) == observed
    assert len(mock.calls) == 14
