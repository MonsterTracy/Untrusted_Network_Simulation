"""Run 合同，公开任务与执行元数据同一次封存。"""

from dataclasses import dataclass
from pathlib import Path

from werewolf.artifact_io import (
    canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, read_artifact_file,
)
from werewolf.tom_llm.common import digest, require, require_digest, strict_json
from werewolf.tom_llm.model_spec import LOCAL_MODELS, ModelSpec, check_cpu_parity, execution_settings, input_limit, wire
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES, CloudSpec, DeepSeekResponsesSpec, open_cloud_spec
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import (
    RAW_LOCAL_MODELS, REGISTERED_RAW_CONDITIONS, ROW_FIELDS, SET_REPORT_METHODS, THINKING_PAIRS,
    public_tasks, validate_task,
)

VERSION = "classic7_bounded_weight_execution"
SELECTION_DIGEST = "0d3da7b28cf287bb52ce3713c8da33f527302da25c8436fc1e24a257e6393a11"
PUBLIC_ROWS_DIGEST = "98838cf4aa619bb83e6ac6d46d39d28223ec6e8cae86de17acc6b4ca90492d47"
PUBLIC_COUNTS = (30, 360, 2068)
TEST_SCOPE = "independent_test"
API_SMOKE_SCOPE = "api_smoke"
TEST_SELECTION_DIGEST = "519d71c647d6d20e46071807f59a89e798a296e77f08d839d3487ff1981f2ebe"
TEST_PUBLIC_ROWS_DIGEST = "07c3a78dc0ff7ab0644cab8f526af48dc033cc57f1ca2b8d815bbd17051920d8"
TEST_PUBLIC_COUNTS = (150, 2027, 11614)
# 各冻结 Test 中 raw-non-thinking 合同的完整有序 Task 摘要，包含原始消息。
TEST_PROMPT_TASK_DIGESTS = {
    SET_PROTOCOL: "b9180db91fc936cbe0f2eef1b597d1f95d6169d4ef544b12db98d95e72dd374b",
    DISTRIBUTION_PROTOCOL: "71d4bf4b75df0a2aac2cef3edc4166be74dc3396d83cb299d10d03ac417035f1",
}
TEST_GPU = "GPU-e8d88dbd-c81d-e4b4-5475-d0b226b41721"
TEST_ENV = "/data/yuxiao/envs/untrusted-network-simulation-vllm"
# 顺序为已验收 Development 的 ModelSpec 和物理模型资产摘要。
TEST_MODEL_BINDINGS = {
    "raw-non-thinking": (
        "bb3eb3aead8d02745633e1533c4cefc0c5e031737f023a29498769032da19592",
        "fad06301222a9159f22237ee4dc34b83dc2268b2f14587ee30965e7e4caa6e3b"),
    "qwen3-raw": (
        "ab75993727ba93f1756f7d034f75939e176a4dca6bf0330a2004580a4c03b964",
        "6d1c2d52d4ffa89101c0d7d39c9d4b95f5808d43732ee7b1cbe8f889f59e3866"),
    "mistral-raw": (
        "441d6602634e3af5975aaf65289186c74121f40253f0b79d5cafea311b589ef0",
        "4d8891881a20b60b6be865cf787ec7666e8cf8e5ceea3440453087a48fae4bb4"),
    "glm4-raw": (
        "f7d04df9833f9cc308a763f2a212b10f13c4d797ddd3f536a3c286b1149e8672",
        "99e08f110e243b4b70d4fbb603564be9eaa4aa316541fa372817ad18b66c332e"),
    "gemma4-raw": (
        "3a60d04fc7199efaff7c1ecd7a619ec8ee20d4497aa386e093f7c9166d02657a",
        "55760226a10bdf9eb5b2e5aae774932db347eb215f7737914d2b9f75570f6b00"),
    "hunyuan7b-raw": (
        "b4526abbffd60558c62c6be62d1bea46f3af3ebbfceb4adbc037fe93dcdef69d",
        "aca1776489093dc6d376bbae6551f200172b3dbc17641c74cf4ed329acede79e"),
}
HISTORICAL_ROOT = Path("/data/yuxiao/TomBaseline-data/experiments/development")
SMOKE_ROWS = (
    ("001129-seed-2497410326214509715", "000003", 0),
    ("004240-seed-7861661225609285074", "000017", 2),
    ("004926-seed-4291695289986042608", "000013", 0),
    ("005234-seed-993088438472327170", "000061", 4),
)
GAME_PREFIX = "paper-canonical-qwen35-9b-5800-v1-game-"
SMOKE_TASKS = tuple((GAME_PREFIX + game, f"{GAME_PREFIX}{game}-pre-{pre}", observer)
                    for game, pre, observer in SMOKE_ROWS)
LOCAL_SMOKE = {"raw-non-thinking", "raw-thinking", *RAW_LOCAL_MODELS}


def safe_path(path):
    p = Path(path).absolute()
    require(".." not in p.parts and not any(q.is_symlink() for q in (p, *p.parents)),
            "absolute path without traversal/symlinks required")
    return p


def new_destination(path):
    path = safe_path(path)
    require(not path.is_relative_to(HISTORICAL_ROOT) and not path.exists()
            and not any((p / name).exists() for p in path.parents
                        for name in ("manifest.json", "contract/manifest.json")),
            "new destination outside historical and sealed evidence required")
    return path


@dataclass
class Run:
    root: Path
    artifact: object
    record: dict
    tasks: list | None
    spec: ModelSpec | CloudSpec

    @property
    def key(self):
        return self.spec.key

    @property
    def protocol(self):
        return self.artifact.manifest["schema_version"]


def row_keys(rows):
    return [tuple(row[k] for k in ROW_FIELDS) for row in rows]


def require_development_population(selection, keys):
    require(len(keys) == len(set(keys)), "duplicate public row identity")
    pre_count = len({key[:2] for key in keys})
    require((len(selection["game_bundles"]), pre_count, len(keys)) == PUBLIC_COUNTS
            and digest(selection) == SELECTION_DIGEST and digest(keys) == PUBLIC_ROWS_DIGEST,
            "incomplete or different frozen Development population")


def require_test_population(selection, keys):
    require(selection["scope"] == TEST_SCOPE and digest(selection) == TEST_SELECTION_DIGEST
            and (len(selection["game_bundles"]), len({key[:2] for key in keys}), len(keys)) == TEST_PUBLIC_COUNTS
            and len(set(keys)) == len(keys) and digest(keys) == TEST_PUBLIC_ROWS_DIGEST,
            "incomplete or different frozen Independent Test population")


def _require_test_record(record, protocol):
    runtime = record["runtime"]
    name = record["run_id"]
    if name in DEEPSEEK_RESPONSES:
        require(record["scope"] == TEST_SCOPE and DEEPSEEK_RESPONSES[name] == protocol
                and runtime is None and record["model_evidence"] is None, "invalid DeepSeek Test binding")
    else:
        require(record["mode"] == "live" and runtime is not None
                and runtime["gpu_uuid"] == TEST_GPU and runtime["environment_prefix"] == TEST_ENV
                and (record["model_spec_digest"], digest(record["model_evidence"]))
                == TEST_MODEL_BINDINGS[THINKING_PAIRS.get(name, name)], "Independent Test model or runtime binding drift")
    if name in DEEPSEEK_RESPONSES or name in THINKING_PAIRS:
        require(record.get("historical_task_sequence_digest") == TEST_PROMPT_TASK_DIGESTS[protocol],
                "Run lacks the frozen historical Prompt binding")
    if record["scope"] == TEST_SCOPE:
        from werewolf.tom_llm.evaluation import DISTRIBUTION_EVALUATION_DIGEST, TEST_EVALUATION_DIGEST

        expected = DISTRIBUTION_EVALUATION_DIGEST if protocol == DISTRIBUTION_PROTOCOL else TEST_EVALUATION_DIGEST
        require(record.get("evaluation_protocol_digest") == expected, "Independent Test evaluation protocol mismatch")
    require_digest(record.get("wire_digest"))


def _require_historical_tasks(tasks, protocol):
    # 只还原条件标识，其他字段及消息字节逐行参与校验。
    sequence_digest = digest([digest({**task, "condition": "raw-non-thinking"}) for task in tasks])
    require(sequence_digest == TEST_PROMPT_TASK_DIGESTS[protocol], "Task or historical Prompt drift")
    return sequence_digest


def smoke_positions(tasks, counts, phases):
    """按完整 Raw 输入长度挑选不同 PRE，补一个尚未覆盖的公开阶段。"""
    ranked = sorted(range(len(tasks)), key=lambda i: (counts[i], i))
    chosen = []
    used = set()
    for candidates in (reversed(ranked), iter(ranked),
                       iter(sorted(ranked, key=lambda i: abs(counts[i] - counts[ranked[len(ranked)//2]])))):
        i = next((i for i in candidates if (tasks[i]["game_id"], tasks[i]["boundary_id"]) not in used), None)
        if i is not None:
            chosen.append(i)
            used.add((tasks[i]["game_id"], tasks[i]["boundary_id"]))
    require(len(chosen) == 3, "smoke needs three distinct public PREs")
    covered = {phases[(tasks[i]["game_id"], tasks[i]["boundary_id"])] for i in chosen}
    extra = next((i for i in ranked if phases[(tasks[i]["game_id"], tasks[i]["boundary_id"])] not in covered), None)
    if extra is not None:
        chosen.append(extra)
    return sorted(chosen)


def prepare_run(destination, *, run_id, split_path, collection, checkpoint, smoke=False,
                runtime=None, count_tokens=None, cloud_spec=None, request_limit=None, protocol=VERSION,
                scope="development", physical_attempt_limit=None):
    """先核验完整公开人口与 Tokenizer 预算，再发布任务或选择独立冒烟子集。"""
    from werewolf.tom_llm.physical import verify_model

    cloud = cloud_spec is not None
    responses = isinstance(cloud_spec, DeepSeekResponsesSpec)
    distribution = protocol == DISTRIBUTION_PROTOCOL
    thinking = run_id in THINKING_PAIRS and protocol in REGISTERED_RAW_CONDITIONS
    if responses:
        require(scope == TEST_SCOPE and protocol == cloud_spec.protocol and not smoke,
                "DeepSeek requires its matching Independent Test protocol")
    else:
        require(physical_attempt_limit is None, "physical attempt limit is specific to DeepSeek Responses")
        require(scope == "development" or scope == TEST_SCOPE and protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
                and (run_id in SET_REPORT_METHODS or thinking) and not smoke and runtime is not None,
                "unsupported Independent Test preparation")
        require(not thinking or scope == TEST_SCOPE, "Thinking Set requires Independent Test scope"
                if not distribution else "Thinking Distribution requires Independent Test scope")
        require(not distribution or not cloud and (run_id in SET_REPORT_METHODS or thinking)
                and (smoke or scope == TEST_SCOPE), "Distribution requires the fixed Smoke or Independent Test")
        require(protocol in (VERSION, DISTRIBUTION_PROTOCOL)
                or protocol == SET_PROTOCOL and not cloud and run_id in REGISTERED_RAW_CONDITIONS[SET_PROTOCOL],
                "Set requires a local Raw condition")
    if cloud:
        require(isinstance(cloud_spec, CloudSpec) and cloud_spec.key == run_id
                and run_id not in LOCAL_MODELS and runtime is None,
                "invalid cloud Run configuration")
        require(not smoke or cloud_spec.record()["history"] == "raw", "cloud smoke requires Raw history")
    else:
        require(run_id in LOCAL_MODELS and (not smoke or run_id in LOCAL_SMOKE),
                "unknown Run condition or smoke scope")
        require(request_limit is None, "request limit is only used for cloud runs")
    destination = new_destination(destination)
    source = source_identity()
    spec = cloud_spec if cloud else ModelSpec(LOCAL_MODELS[run_id])
    execution = execution_settings(spec, run_id)
    mock = callable(count_tokens)
    require(cloud or mock == (runtime is None), "provide a real runtime or an explicit Mock token counter")
    if not mock:
        require(source["source_inventory_clean"], "live execution requires committed Source")
    split, selection = (open_selection(split_path, scope=TEST_SCOPE) if scope == TEST_SCOPE
                        else open_selection(split_path, checkpoint=checkpoint))
    prefixes = [pre for _, pres in public_games(split, collection, selection) for pre in pres]
    tasks = list(public_tasks(prefixes, condition=run_id, history=spec.record()["history"] if cloud else None,
                              protocol=protocol))
    keys = row_keys(tasks)
    if scope == TEST_SCOPE:
        require_test_population(selection, keys)
    else:
        require_development_population(selection, keys)
    model_evidence = None
    if cloud:
        if smoke:
            lookup = {(t["game_id"], t["boundary_id"], t["observer"]): t for t in tasks}
            require(all(k in lookup for k in SMOKE_TASKS), "missing frozen cloud smoke request")
            tasks = [lookup[k] for k in SMOKE_TASKS]
            keys = row_keys(tasks)
            if request_limit is None:
                request_limit = len(SMOKE_TASKS)
        budget = {"status": "CLOUD_NATIVE_USAGE", "request_limit": request_limit}
        if responses:
            budget["physical_attempt_limit"] = physical_attempt_limit
    else:
        if mock:
            token_rows = [(count_tokens(t["messages"]), None) for t in tasks]
        else:
            directory = runtime["argv_options"]["model"]
            model_evidence = verify_model(spec, directory)
            token_rows = check_cpu_parity(tasks, spec, directory, execution)
        if smoke and protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL):
            lookup = {(t["game_id"], t["boundary_id"], t["observer"]): i for i, t in enumerate(tasks)}
            require(all(k in lookup for k in SMOKE_TASKS), "missing frozen Set smoke request")
            positions = [lookup[k] for k in SMOKE_TASKS]
        elif smoke:
            phases = {(pre.game_id, pre.boundary_id): pre.public_event_history.current_state.phase.value
                      for pre in prefixes}
            positions = smoke_positions(tasks, [n for n, _ in token_rows], phases)
        if smoke:
            tasks = [tasks[i] for i in positions]
            token_rows = [token_rows[i] for i in positions]
            keys = row_keys(tasks)
        counts = [n for n, _ in token_rows]
        budget = {"status": "MOCK_NOT_CPU_PARITY" if mock else "CPU_PARITY_PASS", "input_token_counts": counts,
                  "request_count": len(counts), "maximum_input_tokens": max(counts), "input_tokens_total": sum(counts),
                  "input_ids_sequence_digest": None if mock else digest([d for _, d in token_rows])}
    scope = "smoke" if smoke else scope
    record = {"run_id": run_id, "scope": scope, "mode": "mock" if mock else "live", "source": source,
              "model": spec.key, "model_spec": spec.record(), "model_spec_digest": spec.digest,
              "selection": selection, "execution": execution,
              "request_count": len(tasks), "task_digests": [digest(task) for task in tasks],
              "row_identity_digest": digest(keys), "runtime": runtime, "model_evidence": model_evidence, "budget": budget}
    if scope == TEST_SCOPE or distribution:
        record["wire_digest"] = digest([digest(wire(t, spec, execution)) for t in tasks])
        if responses or thinking:
            record["historical_task_sequence_digest"] = _require_historical_tasks(tasks, protocol)
        if scope == TEST_SCOPE:
            from werewolf.tom_llm.evaluation import DISTRIBUTION_EVALUATION_DIGEST, TEST_EVALUATION_DIGEST

            record["evaluation_protocol_digest"] = DISTRIBUTION_EVALUATION_DIGEST if distribution else TEST_EVALUATION_DIGEST
        _require_test_record(record, protocol)
    _validate_budget(record)
    artifact = publish_artifact(destination / "contract", manifest_fields={
        "artifact_type": "tom_baseline_run", "schema_version": protocol, "scope": scope, "record_digest": digest(record),
    }, files={"record.json": canonical_json_bytes(record), "requests.jsonl": canonical_jsonl_bytes(tasks)})
    return Run(destination, artifact, record, tasks, spec)


def _validate_budget(record):
    budget = record["budget"]
    if "response_decoder" in record["execution"]:
        limit = budget.get("request_limit")
        fields = {"status", "request_limit"}
        if record["run_id"] in DEEPSEEK_RESPONSES:
            fields.add("physical_attempt_limit")
            require(type(budget.get("physical_attempt_limit")) is int
                    and budget["physical_attempt_limit"] >= record["request_count"] == limit,
                    "set the exact logical population and an explicit physical attempt limit")
        require(set(budget) == fields and budget["status"] == "CLOUD_NATIVE_USAGE"
                and type(limit) is int and limit >= record["request_count"] > 0
                and (record["scope"] != "smoke" or limit == len(SMOKE_TASKS)), "invalid cloud request limit")
        return
    counts = budget["input_token_counts"]
    limit = input_limit(record["execution"])
    require(counts and len(counts) == budget["request_count"] == record["request_count"]
            and all(type(n) is int and 0 < n <= limit for n in counts)
            and budget["maximum_input_tokens"] == max(counts) and budget["input_tokens_total"] == sum(counts),
            "full PRE exceeds token budget or saved counts differ; no filtering/truncation")


def open_run(root, *, with_tasks=True, check_source=False, protocol=VERSION, api_smoke=False):
    """status/stop 只消费合同元数据。"""
    root = safe_path(root)
    require(protocol in (VERSION, SET_PROTOCOL, DISTRIBUTION_PROTOCOL), "unsupported Run protocol")
    artifact = open_artifact_envelope(root / "contract", expected_artifact_type="tom_baseline_run",
                                     expected_schema_version=protocol)
    require(set(artifact.manifest["file_table"]) == {"record.json", "requests.jsonl"}, "Run inventory drift")
    record = strict_json(read_artifact_file(artifact, "record.json"))
    require(digest(record) == artifact.manifest["record_digest"], "Run record digest drift")
    if api_smoke or record["scope"] == API_SMOKE_SCOPE:
        require(api_smoke and with_tasks and record["scope"] == artifact.manifest["scope"] == API_SMOKE_SCOPE,
                "API Smoke requires its independent readback entry")
        from werewolf.tom_llm.api_smoke import validate_smoke_run

        return validate_smoke_run(root, artifact, record, check_source=check_source)
    cloud = "provider" in record["model_spec"]
    condition = record["run_id"]
    require(cloud != (condition in LOCAL_MODELS), "Run condition and provider type differ")
    spec = open_cloud_spec(record["model_spec"]) if cloud else ModelSpec(LOCAL_MODELS[condition])
    responses = isinstance(spec, DeepSeekResponsesSpec)
    thinking = condition in THINKING_PAIRS and protocol in REGISTERED_RAW_CONDITIONS
    require(responses or protocol != SET_PROTOCOL or not cloud and condition in REGISTERED_RAW_CONDITIONS[SET_PROTOCOL],
            "invalid Set Run condition")
    require(record["model_spec"] == spec.record() and record["model_spec_digest"] == spec.digest
            and record["model"] == spec.key, "ModelSpec drift")
    require(record["execution"] == execution_settings(spec, condition), "execution settings drift")
    scope = record["scope"]
    distribution = protocol == DISTRIBUTION_PROTOCOL
    require(not thinking or scope == TEST_SCOPE, "registered Thinking requires Independent Test scope")
    require(responses or not distribution or not cloud and (condition in SET_REPORT_METHODS or thinking)
            and scope in ("smoke", TEST_SCOPE),
            "invalid Distribution Run condition or scope")
    fixed_smoke = cloud or protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
    smoke_ok = (record["request_count"] == len(SMOKE_TASKS) if fixed_smoke
                else condition in LOCAL_SMOKE and 3 <= record["request_count"] <= 4)
    require(not cloud or scope != "smoke" or spec.record()["history"] == "raw", "cloud smoke requires Raw history")
    if responses:
        scope_ok = scope == TEST_SCOPE and protocol == spec.protocol
    else:
        scope_ok = (scope == "development" or scope == "smoke" and smoke_ok
                    or scope == TEST_SCOPE and protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
                    and (condition in SET_REPORT_METHODS or thinking))
    require(scope == artifact.manifest["scope"] and scope_ok, "unknown Run scope or condition")
    parent = TEST_SCOPE if scope == TEST_SCOPE else "development"
    expected_selection = TEST_SELECTION_DIGEST if scope == TEST_SCOPE else SELECTION_DIGEST
    require(record["selection"]["scope"] == parent and digest(record["selection"]) == expected_selection,
            f"Run does not bind the frozen {parent} Selection")
    if scope == "development":
        require(record["request_count"] == PUBLIC_COUNTS[2] and record["row_identity_digest"] == PUBLIC_ROWS_DIGEST,
                "incomplete Development population")
    if scope == TEST_SCOPE:
        require(record["request_count"] == TEST_PUBLIC_COUNTS[2]
                and record["row_identity_digest"] == TEST_PUBLIC_ROWS_DIGEST, "incomplete Independent Test population")
    if scope == TEST_SCOPE or distribution:
        _require_test_record(record, protocol)
    ids = record["task_digests"]
    require(len(ids) == record["request_count"] == len(set(ids)), "Run task identities drift")
    for task_id in ids:
        require_digest(task_id)
    _validate_budget(record)
    if cloud:
        require(record["mode"] in ("live", "mock") and record["runtime"] is None and record["model_evidence"] is None
                and (record["mode"] == "mock" or record["source"]["source_inventory_clean"]), "invalid cloud Run mode")
    elif record["mode"] == "live":
        require(record["source"]["source_inventory_clean"] and record["runtime"] and record["model_evidence"]
                and record["budget"]["status"] == "CPU_PARITY_PASS", "live preparation missing")
        require_digest(record["budget"]["input_ids_sequence_digest"])
    else:
        require(record["mode"] == "mock" and record["runtime"] is None and record["model_evidence"] is None
                and record["budget"]["status"] == "MOCK_NOT_CPU_PARITY"
                and record["budget"]["input_ids_sequence_digest"] is None, "invalid Mock mode")
    if check_source:
        require(record["source"] == source_identity(), "execution Source changed; no automatic migration")
    tasks = None
    if with_tasks:
        tasks = [validate_task(strict_json(line), cloud_condition=spec.key if cloud else None)
                 for line in read_artifact_file(artifact, "requests.jsonl").splitlines()]
        require([digest(t) for t in tasks] == ids and digest(row_keys(tasks)) == record["row_identity_digest"]
                and all(t["condition"] == condition and t.get("protocol", VERSION) == protocol for t in tasks),
                "Run public task or condition drift")
        if scope == TEST_SCOPE:
            require_test_population(record["selection"], row_keys(tasks))
        if responses or thinking:
            _require_historical_tasks(tasks, protocol)
        if scope == TEST_SCOPE or distribution:
            require(record["wire_digest"] == digest([digest(wire(t, spec, record["execution"])) for t in tasks]),
                    "Independent Test Wire drift")
        if fixed_smoke and scope == "smoke":
            require(tuple((t["game_id"], t["boundary_id"], t["observer"]) for t in tasks) == SMOKE_TASKS,
                    "cloud smoke task identity drift")
    return Run(root, artifact, record, tasks, spec)
