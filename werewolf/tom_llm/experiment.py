"""开发 Run 合同，公开任务与执行元数据同一次封存。"""

from dataclasses import dataclass
from pathlib import Path
import re

from werewolf.artifact_io import (
    canonical_json_bytes, canonical_jsonl_bytes, open_artifact_envelope, publish_artifact, read_artifact_file,
)
from werewolf.tom_llm.common import digest, require, require_digest, strict_json
from werewolf.tom_llm.model_spec import BASELINE_MODEL, ModelSpec, check_cpu_parity
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import HISTORIES, OUTPUTS
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import ROW_FIELDS, public_tasks, validate_task

VERSION = "classic7_suspicion_distribution_execution"


def safe_path(path):
    p = Path(path).absolute()
    require(".." not in p.parts and not any(q.is_symlink() for q in (p, *p.parents)),
            "absolute path without traversal/symlinks required")
    return p


@dataclass
class Run:
    root: Path
    artifact: object
    record: dict
    tasks: list | None
    spec: ModelSpec

    @property
    def key(self):
        return self.spec.key


def row_keys(rows):
    return [tuple(row[k] for k in ROW_FIELDS) for row in rows]


def prepare_run(destination, *, run_id, split_path, collection, checkpoint, history, output,
                runtime=None, count_tokens=None):
    """只消费公开文件和 Epoch 35 清单，先核验整组预算再进行写入。"""
    from werewolf.tom_llm.physical import verify_model

    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id) is not None, "invalid run-id")
    destination = safe_path(destination)
    require(not destination.exists(), "new Run directory required")
    source = source_identity()
    spec = ModelSpec(BASELINE_MODEL)
    mock = runtime is None
    require(mock == callable(count_tokens), "provide a real runtime or an explicit Mock token counter")
    if not mock:
        require(source["source_inventory_clean"], "live execution requires committed Source")
    split, selection = open_selection(split_path, checkpoint=checkpoint)
    if not mock:
        from werewolf.tom_llm.selection import DEVELOPMENT_COUNT
        require(len(selection["game_bundles"]) == DEVELOPMENT_COUNT, "incomplete Development population")
    tasks = [task for _, prefixes in public_games(split, collection, selection)
             for task in public_tasks(prefixes, history=history, output=output)]
    keys = row_keys(tasks)
    require(tasks and len(set(keys)) == len(tasks)
            and {t["game_id"] for t in tasks} == set(selection["game_bundles"]), "incomplete or duplicate public tasks")
    if mock:
        counts = [count_tokens(t["messages"]) for t in tasks]
        budget = {"status": "MOCK_NOT_CPU_PARITY", "input_token_counts": counts,
                  "request_count": len(counts), "maximum_input_tokens": max(counts), "input_tokens_total": sum(counts)}
        model_evidence = None
    else:
        directory = runtime["argv_options"]["model"]
        model_evidence = verify_model(spec, directory)
        budget = check_cpu_parity(tasks, spec, directory)
    record = {
        "run_id": run_id, "mode": "mock" if mock else "live", "source": source,
        "model": spec.key, "model_spec": spec.record(), "model_spec_digest": spec.digest,
        "selection": selection, "history": history, "output": output,
        "request_count": len(tasks), "task_digests": [digest(task) for task in tasks],
        "row_identity_digest": digest(keys), "runtime": runtime, "model_evidence": model_evidence, "budget": budget,
    }
    _validate_budget(record, spec)
    artifact = publish_artifact(destination / "contract", manifest_fields={
        "artifact_type": "tom_baseline_run", "schema_version": VERSION, "record_digest": digest(record),
    }, files={"record.json": canonical_json_bytes(record), "requests.jsonl": canonical_jsonl_bytes(tasks)})
    return Run(destination, artifact, record, tasks, spec)


def _validate_budget(record, spec):
    budget = record["budget"]
    counts = budget["input_token_counts"]
    model = spec.record()
    limit = model["context_length"] - model["decoding"]["max_tokens"]
    require(counts and len(counts) == budget["request_count"] == record["request_count"]
            and all(type(n) is int and 0 < n <= limit for n in counts)
            and budget["maximum_input_tokens"] == max(counts) and budget["input_tokens_total"] == sum(counts),
            "full PRE exceeds token budget or saved counts differ; no filtering/truncation")


def open_run(root, *, with_tasks=True, check_source=False):
    """status/stop 只消费合同元数据。"""
    root = safe_path(root)
    artifact = open_artifact_envelope(root / "contract", expected_artifact_type="tom_baseline_run",
                                     expected_schema_version=VERSION)
    require(set(artifact.manifest["file_table"]) == {"record.json", "requests.jsonl"}, "Run inventory drift")
    record = strict_json(read_artifact_file(artifact, "record.json"))
    require(digest(record) == artifact.manifest["record_digest"], "Run record digest drift")
    spec = ModelSpec(BASELINE_MODEL)
    require(record["model_spec"] == spec.record() and record["model_spec_digest"] == spec.digest
            and record["model"] == spec.key, "ModelSpec drift")
    require(record["history"] in HISTORIES and record["output"] in OUTPUTS, "unknown Run condition")
    ids = record["task_digests"]
    require(len(ids) == record["request_count"] == len(set(ids)), "Run task identities drift")
    for task_id in ids:
        require_digest(task_id)
    _validate_budget(record, spec)
    require(record["selection"]["scope"] == "development", "only Development runs are enabled")
    if record["mode"] == "live":
        from werewolf.tom_llm.selection import DEVELOPMENT_COUNT
        require(record["source"]["source_inventory_clean"] and record["runtime"] and record["model_evidence"]
                and len(record["selection"]["game_bundles"]) == DEVELOPMENT_COUNT
                and record["budget"]["status"] == "CPU_PARITY_PASS"
                and record["budget"]["model_spec_digest"] == spec.digest, "live preparation missing")
    else:
        require(record["mode"] == "mock" and record["runtime"] is None and record["model_evidence"] is None
                and record["budget"]["status"] == "MOCK_NOT_CPU_PARITY", "invalid Mock mode")
    if check_source:
        require(record["source"] == source_identity(), "execution Source changed; no automatic migration")
    tasks = None
    if with_tasks:
        tasks = [validate_task(strict_json(line)) for line in read_artifact_file(artifact, "requests.jsonl").splitlines()]
        require([digest(t) for t in tasks] == ids and digest(row_keys(tasks)) == record["row_identity_digest"]
                and all(t["history"] == record["history"] and t["output"] == record["output"] for t in tasks),
                "Run public task or condition drift")
    return Run(root, artifact, record, tasks, spec)
