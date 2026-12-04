"""开发 Run 合同，公开任务与执行元数据同一次封存。"""

from dataclasses import dataclass
from pathlib import Path

from werewolf.artifact_io import (
    canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, read_artifact_file,
)
from werewolf.tom_llm.common import digest, require, require_digest, strict_json
from werewolf.tom_llm.model_spec import LOCAL_MODELS, ModelSpec, check_cpu_parity, execution_settings, input_limit
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import CloudSpec
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import RAW_LOCAL_MODELS, ROW_FIELDS, SET_CONDITIONS, public_tasks, validate_task

VERSION = "classic7_bounded_weight_execution"
SELECTION_DIGEST = "0d3da7b28cf287bb52ce3713c8da33f527302da25c8436fc1e24a257e6393a11"
PUBLIC_ROWS_DIGEST = "98838cf4aa619bb83e6ac6d46d39d28223ec6e8cae86de17acc6b4ca90492d47"
PUBLIC_COUNTS = (30, 360, 2068)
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
                runtime=None, count_tokens=None, cloud_spec=None, request_limit=None, protocol=VERSION):
    """先核验完整公开人口与 Tokenizer 预算，再发布任务或选择独立冒烟子集。"""
    from werewolf.tom_llm.physical import verify_model

    cloud = cloud_spec is not None
    require(protocol == VERSION or protocol == SET_PROTOCOL and not cloud and run_id in SET_CONDITIONS,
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
    split, selection = open_selection(split_path, checkpoint=checkpoint)
    prefixes = [pre for _, pres in public_games(split, collection, selection) for pre in pres]
    tasks = list(public_tasks(prefixes, condition=run_id, history=spec.record()["history"] if cloud else None,
                              protocol=protocol))
    keys = row_keys(tasks)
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
    else:
        if mock:
            token_rows = [(count_tokens(t["messages"]), None) for t in tasks]
        else:
            directory = runtime["argv_options"]["model"]
            model_evidence = verify_model(spec, directory)
            token_rows = check_cpu_parity(tasks, spec, directory, execution)
        if smoke and protocol == SET_PROTOCOL:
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
    scope = "smoke" if smoke else "development"
    record = {"run_id": run_id, "scope": scope, "mode": "mock" if mock else "live", "source": source,
              "model": spec.key, "model_spec": spec.record(), "model_spec_digest": spec.digest,
              "selection": selection, "execution": execution,
              "request_count": len(tasks), "task_digests": [digest(task) for task in tasks],
              "row_identity_digest": digest(keys), "runtime": runtime, "model_evidence": model_evidence, "budget": budget}
    _validate_budget(record)
    artifact = publish_artifact(destination / "contract", manifest_fields={
        "artifact_type": "tom_baseline_run", "schema_version": protocol, "scope": scope, "record_digest": digest(record),
    }, files={"record.json": canonical_json_bytes(record), "requests.jsonl": canonical_jsonl_bytes(tasks)})
    return Run(destination, artifact, record, tasks, spec)


def _validate_budget(record):
    budget = record["budget"]
    if "response_decoder" in record["execution"]:
        limit = budget.get("request_limit")
        require(set(budget) == {"status", "request_limit"} and budget["status"] == "CLOUD_NATIVE_USAGE"
                and type(limit) is int and limit >= record["request_count"] > 0
                and (record["scope"] != "smoke" or limit == len(SMOKE_TASKS)), "invalid cloud request limit")
        return
    counts = budget["input_token_counts"]
    limit = input_limit(record["execution"])
    require(counts and len(counts) == budget["request_count"] == record["request_count"]
            and all(type(n) is int and 0 < n <= limit for n in counts)
            and budget["maximum_input_tokens"] == max(counts) and budget["input_tokens_total"] == sum(counts),
            "full PRE exceeds token budget or saved counts differ; no filtering/truncation")


def open_run(root, *, with_tasks=True, check_source=False, protocol=VERSION):
    """status/stop 只消费合同元数据。"""
    root = safe_path(root)
    require(protocol in (VERSION, SET_PROTOCOL), "unsupported Run protocol")
    artifact = open_artifact_envelope(root / "contract", expected_artifact_type="tom_baseline_run",
                                     expected_schema_version=protocol)
    require(set(artifact.manifest["file_table"]) == {"record.json", "requests.jsonl"}, "Run inventory drift")
    record = strict_json(read_artifact_file(artifact, "record.json"))
    require(digest(record) == artifact.manifest["record_digest"], "Run record digest drift")
    cloud = "provider" in record["model_spec"]
    condition = record["run_id"]
    require(cloud != (condition in LOCAL_MODELS), "Run condition and provider type differ")
    require(protocol != SET_PROTOCOL or not cloud and condition in SET_CONDITIONS, "invalid Set Run condition")
    spec = CloudSpec(record["model_spec"]) if cloud else ModelSpec(LOCAL_MODELS[condition])
    require(record["model_spec"] == spec.record() and record["model_spec_digest"] == spec.digest
            and record["model"] == spec.key, "ModelSpec drift")
    require(record["execution"] == execution_settings(spec, condition), "execution settings drift")
    scope = record["scope"]
    smoke_ok = (record["request_count"] == len(SMOKE_TASKS) if cloud or protocol == SET_PROTOCOL
                else condition in LOCAL_SMOKE and 3 <= record["request_count"] <= 4)
    require(not cloud or scope != "smoke" or spec.record()["history"] == "raw", "cloud smoke requires Raw history")
    require(scope == artifact.manifest["scope"] and (scope == "development" or scope == "smoke" and smoke_ok),
            "unknown Run scope or condition")
    require(record["selection"]["scope"] == "development" and digest(record["selection"]) == SELECTION_DIGEST,
            "Run does not bind the frozen Development Selection")
    if scope == "development":
        require(record["request_count"] == PUBLIC_COUNTS[2] and record["row_identity_digest"] == PUBLIC_ROWS_DIGEST,
                "incomplete Development population")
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
        if (cloud or protocol == SET_PROTOCOL) and scope == "smoke":
            require(tuple((t["game_id"], t["boundary_id"], t["observer"]) for t in tasks) == SMOKE_TASKS,
                    "cloud smoke task identity drift")
    return Run(root, artifact, record, tasks, spec)
