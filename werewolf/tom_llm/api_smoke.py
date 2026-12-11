"""隔离 DeepSeek 合成 Smoke、进程级凭证和共享预算。"""

from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, publish_artifact, read_artifact_file
from werewolf.artifact_io.canonical import ensure_durable_directory
from werewolf.canonical_collection import (
    V1_SPEECH_PARSER_VERSION, V1_SPEECH_PROMPT_VERSION, V1AnnotationStatus, V1PerceptionAttempt,
    construct_authoritative_pre_prefix, construct_v1_speech_annotation, freeze_public_event_history,
)
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.tom_llm.common import digest, require, strict_json
from werewolf.tom_llm.experiment import API_SMOKE_SCOPE, Run, open_run, row_keys, safe_path
from werewolf.tom_llm.live_runner import HttpsTransport, Journal, read_predictions, recover_received, run_lock, run_model
from werewolf.tom_llm.model_spec import wire
from werewolf.tom_llm.multimodel import committed_source, source_identity
from werewolf.tom_llm.provider_semantics import DEEPSEEK_PRICES, DeepSeekResponsesSpec
from werewolf.tom_llm.task import public_tasks

SMOKE_ROOT = Path("/data/yuxiao/TomBaseline-data/experiments/deepseek-flash-api-smoke")
CREDENTIALS = Path("/data/yuxiao/TomBaseline-data/credentials/providers.env")
CREDENTIAL_ENV = "DEEPSEEK_API_KEY"
CONDITIONS = {"set": "deepseek-flash-set-nt", "distribution": "deepseek-flash-distribution-nt"}
QUALIFIED_SMOKE_SOURCE = "2c08d25d78337dc58e68614160e31727a7d79e7a"
QUALIFIED_SMOKE = {
    "set": ("7515587ae7979401061740b87d4cd4c48ae5bcc3aa784b7fdc233b803863b807",
            "61c13e331e8b5cffda33ee000d5a81dc0ba6c00c7fb73721e97e773fb50a9950"),
    "distribution": ("a165f04403a0ea3a7647086abf49c012c2251ca351c8ed780abaedb8da4ec675",
                     "c4d4000dc48fe6ce3a11c54d17d6c7ba3a4567188105db79694cc78cbb14790a"),
}
ATTEMPTS = len(PLAYER_IDS)
MAX_OUTPUT = 512
CONTEXT_LENGTH = 1_000_000
FEE_LIMIT = Decimal("1.00")
PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing/"
INCOMPLETE_HALT = "DeepSeek Responses status=incomplete; API Smoke batch halted; no further dispatch"
KEY_ASSIGNMENT = re.compile(rb"^[ \t]*(?:export[ \t]+)?DEEPSEEK_API_KEY\b(.*)$")
KEY_VALUE = re.compile(rb"""[ \t]*=[ \t]*(?:([A-Za-z0-9_.~-]+)|"([A-Za-z0-9_.~-]+)"|'([A-Za-z0-9_.~-]+)')[ \t]*(?:#.*)?""")


def _read_key(path):
    """按数据文件解析唯一目标绑定，同时核验打开后的目录和文件。"""
    path = safe_path(path)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = os.open(path.anchor, directory_flags)
        try:
            for part in path.parts[1:-1]:
                child = os.open(part, directory_flags, dir_fd=parent)
                os.close(parent)
                parent = child
            metadata = os.fstat(parent)
            require(metadata.st_uid == os.getuid() and stat.S_IMODE(metadata.st_mode) == 0o700,
                    "API Smoke credential directory requires executor ownership and mode 700")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as stream:
                metadata = os.fstat(stream.fileno())
                require(stat.S_ISREG(metadata.st_mode) and metadata.st_uid == os.getuid()
                        and stat.S_IMODE(metadata.st_mode) == 0o600,
                        "API Smoke credential file requires executor ownership and mode 600")
                key = None
                for line in stream:
                    assignment = KEY_ASSIGNMENT.fullmatch(line.rstrip(b"\r\n"))
                    if assignment is None:
                        continue
                    match = KEY_VALUE.fullmatch(assignment[1])
                    require(key is None and match is not None, "duplicate or invalid DEEPSEEK_API_KEY binding")
                    key = next(value for value in match.groups() if value is not None)
        finally:
            os.close(parent)
    except OSError:
        raise ValueError("cannot open protected API Smoke credential file") from None
    require(key is not None, "DEEPSEEK_API_KEY missing from protected file")
    return key.decode("ascii")


def _credential_transports(path, specs):
    # 凭证只在构造传输对象时注入，恢复环境后才启动任何子进程。
    previous = os.environ.get(CREDENTIAL_ENV)
    try:
        os.environ[CREDENTIAL_ENV] = _read_key(path)
        transports = {arm: HttpsTransport(spec) for arm, spec in specs.items()}
        require(bool(os.environ.get(CREDENTIAL_ENV)) and len(transports) == len(specs),
                "API Smoke credential injection failed")
    finally:
        if previous is None:
            os.environ.pop(CREDENTIAL_ENV, None)
        else:
            os.environ[CREDENTIAL_ENV] = previous
    child = subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-c", 'import os, sys; sys.exit("DEEPSEEK_API_KEY" in os.environ)'],
        env={name: value for name, value in os.environ.items() if name != CREDENTIAL_ENV},
        capture_output=True, check=False, timeout=10,
    )
    require(child.returncode == 0, "API Smoke credential leaked to the verification subprocess")
    evidence = {"credential_visible_during_initialization": True, "https_transports_constructed": len(transports),
                "process_environment_restored": os.environ.get(CREDENTIAL_ENV) == previous,
                "credential_visible_in_verification_subprocess": False}
    return transports, evidence


def _synthetic_prefix():
    events = [
        {"event_type": "phase_change", "day": 0, "phase": "night"},
        {"event_type": "death_announcement", "dead_players": []},
        {"event_type": "phase_change", "day": 1, "phase": "discussion"},
        {"event_type": "turn_start", "speaker": "player1"},
        {"event_type": "public_speech", "speaker": "player1", "raw_text": "平安夜，我先听听大家的发言。"},
        {"event_type": "turn_start", "speaker": "player2"},
    ]
    rows = [dict(event_id=f"event-{index:06d}", event_index=index, **event) for index, event in enumerate(events)]
    # 合成标注只用于校验 PRE 结构。观察链接没有任何报告载荷。
    annotation = construct_v1_speech_annotation(
        freeze_public_event_history(rows[:-1]), status=V1AnnotationStatus.NO_ACTION, actions=(),
        attempts=(V1PerceptionAttempt(1, "synthetic-speech", "synthetic", "synthetic",
                                      V1_SPEECH_PROMPT_VERSION, V1_SPEECH_PARSER_VERSION,
                                      V1AnnotationStatus.NO_ACTION, "NONE", None, None),),
    )
    return construct_authoritative_pre_prefix(
        game_id="synthetic-api-smoke", boundary_id="synthetic-api-smoke-pre", step_index=len(rows) - 1,
        report_trigger_id="synthetic-trigger", current_speaker="player2", alive_observer_ids=PLAYER_IDS,
        public_event_history=freeze_public_event_history(rows), v1_annotations=(annotation,),
        belief_observation_ids_by_observer={seat: f"synthetic-link-{seat}" for seat in PLAYER_IDS},
    )


def _specs():
    return {arm: DeepSeekResponsesSpec({
        "run_id": condition, "provider": "deepseek", "interface": "responses", "history": "raw",
        "endpoint": "https://api.deepseek.com/responses", "request_model": "deepseek-flash",
        "expected_response_identity": "deepseek-flash", "reasoning": "none", "max_output_tokens": MAX_OUTPUT,
        "input_token_budget": CONTEXT_LENGTH - MAX_OUTPUT, "timeout_seconds": 60, "credential_env": CREDENTIAL_ENV,
    }) for arm, condition in CONDITIONS.items()}


def _peak_cost(inputs, outputs, cached=0):
    cached_rate, input_rate, output_rate = map(Decimal, DEEPSEEK_PRICES["peak"])
    return (cached * cached_rate + (inputs - cached) * input_rate + outputs * output_rate) / 1_000_000


def _contract(spec, source, mode):
    prefix = _synthetic_prefix()
    tasks = list(public_tasks((prefix,), condition=spec.key, history="raw", protocol=spec.protocol))
    execution = spec.execution()
    requests = [wire(task, spec, execution) for task in tasks]
    request_sizes = [len(canonical_json_bytes(request)) for request in requests]
    # 预检估算覆盖完整请求和 1024 个额外输入 token。派发前另按厂商上下文上限预留。
    planned_input = sum(size + 1024 for size in request_sizes)
    record = {
        "run_id": f"{spec.key}-smoke", "model": spec.key, "scope": API_SMOKE_SCOPE, "mode": mode, "source": source,
        "model_spec": spec.record(), "model_spec_digest": spec.digest, "execution": execution,
        "population": {"origin": "synthetic", "game_id": prefix.game_id, "boundary_id": prefix.boundary_id,
                       "prefix_digest": prefix.prefix_digest, "observer_ids": list(prefix.alive_observer_ids)},
        "request_count": len(tasks), "task_digests": [digest(task) for task in tasks], "row_identity_digest": digest(row_keys(tasks)),
        "prompt_digest": digest([digest(request["input"]) for request in requests]),
        "schema_digest": digest([digest(request["text"]["format"]["schema"]) for request in requests]),
        "wire_digest": digest([digest(request) for request in requests]),
        "budget": {"request_limit": ATTEMPTS, "physical_attempt_limit": ATTEMPTS,
                   "max_output_tokens_total": ATTEMPTS * MAX_OUTPUT, "shared_fee_limit_usd": str(FEE_LIMIT),
                   "request_sizes_bytes": request_sizes, "estimated_input_tokens": planned_input,
                   "estimated_peak_no_cache_usd": str(_peak_cost(planned_input, ATTEMPTS * MAX_OUTPUT)),
                   "provider_context_length": CONTEXT_LENGTH,
                   "per_dispatch_peak_reserve_usd": str(_peak_cost(CONTEXT_LENGTH, MAX_OUTPUT)),
                   "pricing_url": PRICING_URL},
    }
    return record, tasks


def _check_planned_fees(records):
    planned = sum(Decimal(record["budget"]["estimated_peak_no_cache_usd"]) for record in records)
    require(planned <= FEE_LIMIT, "API Smoke planned cost exceeds shared fee limit")
    return str(planned)


def _prepare_inputs(credential_path, mode):
    specs = _specs()
    _, credentials = _credential_transports(credential_path, specs)
    source = source_identity()
    require(mode in ("mock", "live") and (mode == "mock" or source["source_inventory_clean"]),
            "API Smoke preparation requires committed Source")
    contracts = {arm: _contract(spec, source, mode) for arm, spec in specs.items()}
    fee = _check_planned_fees(record for record, _ in contracts.values())
    return specs, contracts, {**credentials, "source_revision": source["source_revision"],
                              "implementation_digest": source["implementation_digest"],
                              "estimated_peak_no_cache_usd": fee, "shared_fee_limit_usd": str(FEE_LIMIT),
                              "price_snapshot": next(iter(specs.values())).execution()["price_snapshot"],
                              "real_dispatch_enabled": False}


def preflight():
    return _prepare_inputs(CREDENTIALS, "live")[2]


def prepare_smoke(root=None, *, credential_path=None, mode="live"):
    root = safe_path(SMOKE_ROOT if root is None else root)
    require((mode == "live" and root == SMOKE_ROOT) or (mode == "mock" and root != SMOKE_ROOT),
            "API Smoke requires separate live and Mock output roots")
    specs, contracts, _ = _prepare_inputs(CREDENTIALS if credential_path is None else credential_path, mode)
    for arm, (record, tasks) in contracts.items():
        destination = safe_path(root / arm)
        publish_artifact(destination / "contract", manifest_fields={
            "artifact_type": "tom_baseline_run", "schema_version": specs[arm].protocol,
            "scope": API_SMOKE_SCOPE, "record_digest": digest(record),
        }, files={"record.json": canonical_json_bytes(record), "requests.jsonl": canonical_jsonl_bytes(tasks)})
        ensure_durable_directory(destination / "journal")
    return readback(root)


def validate_smoke_run(root, artifact, record, *, check_source):
    arm = root.name
    spec = _specs().get(arm)
    require(spec is not None and artifact.manifest["schema_version"] == spec.protocol, "API Smoke arm or protocol mismatch")
    mode, source = record["mode"], record["source"]
    require(mode in ("mock", "live") and (mode == "mock" or source["source_inventory_clean"]),
            "invalid API Smoke Source mode")
    if check_source:
        require(source_identity() == source, "API Smoke Source changed")
    expected, tasks = _contract(spec, source, mode)
    saved_tasks = [strict_json(line) for line in read_artifact_file(artifact, "requests.jsonl").splitlines()]
    require(record == expected and saved_tasks == tasks, "API Smoke contract or synthetic task identity drift")
    return Run(root, artifact, record, saved_tasks, spec)


def _open_pair(root):
    root = safe_path(root)
    runs = {arm: open_run(root / arm, protocol=spec.protocol, api_smoke=True, check_source=True)
            for arm, spec in _specs().items()}
    require(all(run.record["population"] == runs["set"].record["population"]
                and run.record["mode"] == runs["set"].record["mode"] for run in runs.values()),
            "API Smoke runs do not share the same population and mode")
    _check_planned_fees(run.record for run in runs.values())
    return runs


def _check_observed_fees(journals, *, reserve=Decimal(0)):
    rows = [row for journal in journals for row in journal.rows]
    require(len({row["reply_id"] for row in rows}) == len(rows), "duplicate API Smoke response ID across arms")
    cost = sum(_peak_cost(row["usage"]["input_tokens"], row["usage"]["output_tokens"],
                          row["usage"].get("cached_input_tokens", 0)) if row["usage"]
               else _peak_cost(CONTEXT_LENGTH, MAX_OUTPUT) for row in rows)
    require(cost + reserve <= FEE_LIMIT, "API Smoke shared fee limit: insufficient peak reserve")
    return str(cost)


def verify_formal_qualification(spec):
    """回读对应实测 Seal，用现行构造器重验七席 Prompt、Schema 与 Wire。"""
    arm = next((name for name, run_id in CONDITIONS.items() if run_id == spec.key), None)
    require(arm in QUALIFIED_SMOKE, "DeepSeek Responses requires separate JSON Schema qualification")
    contract_digest, seal_digest = QUALIFIED_SMOKE[arm]
    run = open_run(SMOKE_ROOT / arm, protocol=spec.protocol, api_smoke=True, check_source=False)
    require(run.artifact.manifest_digest == contract_digest and run.record["mode"] == "live"
            and run.record["source"] == committed_source(QUALIFIED_SMOKE_SOURCE)
            and run.spec == spec, "DeepSeek Responses JSON Schema qualification identity drift")
    _, rows = read_predictions(run, seal_digest)
    require(len(rows) == ATTEMPTS and all(
        row["legal_output"] and row["http_status"] == 200
        and row["provider_response"]["status"] == "completed"
        and row["provider_response"]["reasoning"]["effort"] == "none"
        and row["provider_response"]["reasoning_tokens"] == 0
        and (row["provider_response"]["text_format"] or {}).get("type") == "json_schema"
        for row in rows), "DeepSeek Responses JSON Schema qualification evidence incomplete")


def formal_fee_limit(value):
    try:
        limit = Decimal(value) if isinstance(value, str) else Decimal(0)
    except InvalidOperation:
        limit = Decimal(0)
    require(limit.is_finite() and limit > 0,
            "DeepSeek Responses requires an explicit positive --max-fee-usd")
    return limit


def formal_fee_guard(journal, limit):
    """按峰时记账，派发前为尚无用量的新请求预留最大上下文费用。"""
    reserve = _peak_cost(CONTEXT_LENGTH, MAX_OUTPUT)
    seen, cost = 0, Decimal(0)

    def before_dispatch():
        nonlocal seen, cost
        for row in journal.rows[seen:]:
            usage = row["usage"]
            cost += (_peak_cost(usage["input_tokens"], usage["output_tokens"],
                                usage.get("cached_input_tokens", 0)) if usage else reserve)
        seen = len(journal.rows)
        unknown = getattr(journal, "outcomes", {}).get("unknown", 0)
        require(cost + reserve * (1 + unknown) <= limit, "DeepSeek Responses fee limit: insufficient peak reserve")

    return before_dispatch


def readback(root=None):
    runs = _open_pair(SMOKE_ROOT if root is None else root)
    journals, results = {}, {}
    for arm, run in runs.items():
        record = run.record
        seal = read_predictions(run)[0] if (run.root / "seal").exists() else None
        journal = journals[arm] = Journal(run)
        results[arm] = {**{k: record[k] for k in ("run_id", "mode", "population", "task_digests", "row_identity_digest",
                                                 "prompt_digest", "schema_digest", "wire_digest", "budget")},
                        "task_sequence_digest": digest(record["task_digests"]),
                        "contract_digest": run.artifact.manifest_digest,
                        "seal_digest": seal.manifest_digest if seal else None,
                        "journal": journal.summary(),
                        "schema_evidence": {"complete_http_200_receipts": journal.outcomes["raw_receipts"],
                                            "legal_outputs": sum(row["legal_output"] for row in journal.rows),
                                            "transport_failure": journal.smoke_transport_failure,
                                            "server_constraint_enforcement_verified": None}}
    live_acceptance = True if all(run.record["mode"] == "live"
                                  and journals[arm].outcomes["raw_receipts"] == ATTEMPTS
                                  for arm, run in runs.items()) else None
    return {"scope": API_SMOKE_SCOPE, "runs": results, "real_dispatch_enabled": False,
            "live_schema_acceptance": live_acceptance, "live_schema_constraint_enforcement": None,
            "observed_peak_upper_usd": _check_observed_fees(journals.values())}


def _reject_incomplete(status):
    require(status != "incomplete", INCOMPLETE_HALT)


def _reject_undecoded_incomplete(journal):
    # 未知的 incomplete 原因可能无法通过解码。只检查已持久化的 HTTP 回包，保留原事件。
    if journal.current != "received":
        return
    try:
        response = strict_json(journal.received["body"])
    except ValueError:
        return
    if isinstance(response, dict):
        _reject_incomplete(response.get("status"))


def _run_pair(root, runs, transports, *, resume, after_received=None, live=False):
    with run_lock(runs["set"].root):
        journals = {arm: Journal(run) for arm, run in runs.items()}
        require(resume or all(journal.sequence == 0 for journal in journals.values()), "existing API Smoke requires resume")
        sealed = [arm for arm, run in runs.items() if (run.root / "seal").exists()]
        for arm in sealed:
            read_predictions(runs[arm])
        # 先在两组完成离线恢复，避免 Set 派发后才发现 Distribution 的 incomplete。
        for arm, journal in journals.items():
            if journal.current == "received":
                try:
                    recover_received(runs[arm], journal)
                except ValueError:
                    _reject_undecoded_incomplete(journal)
                    raise
        for journal in journals.values():
            for row in journal.rows:
                _reject_incomplete(row["provider_response"]["status"])
        require(all(journal.current == "pending" for journal in journals.values()),
                "API Smoke stopped on an unresolved or rejected attempt; no resend")

        def check_completed(journal):
            # 原始回包和完成事件已写入 Journal；异常时在下一条派发或封存之前停止。
            _reject_incomplete(journal.rows[-1]["provider_response"]["status"])
            _check_observed_fees(journals.values())

        for arm, run in runs.items():
            if arm in sealed:
                continue
            journal = journals[arm]
            try:
                run_model(run, transports[arm], resume=resume, journal=journal, after_received=after_received,
                          before_dispatch=lambda: _check_observed_fees(
                              journals.values(), reserve=_peak_cost(CONTEXT_LENGTH, MAX_OUTPUT)),
                          after_completed=lambda _: check_completed(journal), api_smoke_live=live)
            except ValueError:
                _reject_undecoded_incomplete(journal)
                raise
        return readback(root)


def run_mock_smoke(root, transports, *, resume=False, after_received=None):
    """离线演练只消费 Mock 合同。"""
    runs = _open_pair(root)
    require(set(transports) == set(runs) and all(run.record["mode"] == "mock" for run in runs.values())
            and not any(isinstance(transport, HttpsTransport) for transport in transports.values()),
            "API Smoke offline rehearsal requires Mock contracts and transports")
    return _run_pair(root, runs, transports, resume=resume, after_received=after_received)


def run_live_smoke(*, execute_live=False, resume=False):
    """只在独立授权后由操作者显式启用，使用已经封存的合成合同。"""
    require(execute_live and sys.platform == "linux", "API Smoke requires explicit --execute-live on Ubuntu")
    runs = _open_pair(SMOKE_ROOT)
    require(all(run.record["mode"] == "live" for run in runs.values()), "API Smoke requires live contracts")
    transports, _ = _credential_transports(CREDENTIALS, {arm: run.spec for arm, run in runs.items()})
    # Schema 拒绝、未知终态和原始回包证据全部保留在原 Journal。
    return _run_pair(SMOKE_ROOT, runs, transports, resume=resume, live=True)
