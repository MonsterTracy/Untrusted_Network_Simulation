"""为已停止的 DeepSeek 正式批次封存有界替代授权。"""

from datetime import datetime, timedelta, timezone
from shutil import copyfile

from werewolf.artifact_io import canonical_json_bytes, publish_artifact, read_artifact_file, verify_artifact
from werewolf.tom_llm.common import digest, require, require_digest, strict_json
from werewolf.tom_llm.experiment import TEST_SCOPE, new_destination, open_run
from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES


AUTHORITY = "replacement_authorization"
FEE_CAPS = {"deepseek-flash-set-nt": "7", "deepseek-flash-distribution-nt": "8"}
MAX_REPLACEMENTS = 10


def replacement_binding(journal):
    run = journal.run
    completed = len(journal.rows)
    task_id = journal.ids[completed] if completed < len(journal.ids) else None
    require(DEEPSEEK_RESPONSES.get(run.key) == run.protocol and run.record["scope"] == TEST_SCOPE
            and journal.current == "unknown" and journal.attempt >= 1
            and task_id is not None and all(b["task_id"] != task_id for b in journal.replacement_bindings),
            "replacement requires a first unknown DeepSeek attempt for the task")
    require(journal.attempts + len(journal.ids) - completed <= run.record["budget"]["physical_attempt_limit"],
            "replacement leaves insufficient physical attempts")
    return {
        "parent_contract": run.artifact.manifest_digest, "parent_source": run.record["source"],
        "journal_prefix_sha256": journal.byte_digest.hexdigest(), "unknown_event": journal.previous,
        "unknown_sequence": journal.sequence - 1, "original_attempts": journal.attempts,
        "completed_count": completed, "completed_rows_digest": digest(journal.rows),
        "task_id": task_id, "wire_digest": journal.last_wire_digest,
        "remaining_task_sequence_digest": digest(journal.ids[completed:]),
        "public_row_identity_digest": run.record["row_identity_digest"],
    }


def read_authority(run, expected):
    artifact = verify_artifact(run.root / AUTHORITY, expected_artifact_type="tom_baseline_replacement",
                               expected_schema_version=run.protocol)
    require(artifact.manifest_digest == require_digest(expected)
            and set(artifact.manifest["file_table"]) == {"authorization.json"}, "replacement authority mismatch")
    record = strict_json(read_artifact_file(artifact, "authorization.json"))
    require(record["binding"]["parent_contract"] == run.artifact.manifest_digest
            and record["binding"]["parent_source"] == run.record["source"]
            and record["resume_source"]["source_inventory_clean"]
            and record["continuation_root"] == str(run.root)
            and record["fee_cap_usd"] == FEE_CAPS.get(run.key) and bool(record["researcher_reference"])
            and type(record["max_replacements"]) is int and 1 <= record["max_replacements"] <= MAX_REPLACEMENTS,
            "replacement authority contract, Source or fee mismatch")
    return record


def check_dispatch_window(record, now=None):
    start, end = (datetime.fromisoformat(record[key]) for key in ("dispatch_start", "dispatch_end"))
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    stop = now + timedelta(minutes=5)
    require(start.tzinfo is not None and end.tzinfo is not None and start <= now < stop < end,
            "replacement dispatch window closed")
    require(all(t.weekday() >= 5 or not (1 <= t.hour < 4 or 6 <= t.hour < 10) for t in (now, stop)),
            "replacement dispatch forbidden during peak hours")


def prepare_replacement(parent, destination, *, protocol, unknown_event, task_id, wire_digest, researcher_reference,
                        dispatch_start, dispatch_end, max_replacements=1):
    """创建独立续跑合同，保留封存合同和原 Journal 的每一个字节。"""
    from werewolf.tom_llm.live_runner import Journal
    from werewolf.tom_llm.multimodel import source_identity

    original = open_run(parent, protocol=protocol)
    require(original.record["mode"] == "live" and not (original.root / "seal").exists(),
            "replacement requires an unfinished live contract")
    journal = Journal(original)
    binding = replacement_binding(journal)
    require(all(binding[key] == require_digest(value) for key, value in (
        ("unknown_event", unknown_event), ("task_id", task_id), ("wire_digest", wire_digest))),
        "approved task, Wire or unknown event mismatch")
    source = source_identity()
    require(source["source_inventory_clean"] and isinstance(researcher_reference, str)
            and researcher_reference.strip(), "committed Source and explicit researcher authorization required")
    destination = new_destination(destination)
    require(destination.name == original.key and not destination.is_relative_to(original.root),
            "use an independent DeepSeek continuation root")
    require(type(max_replacements) is int and 1 <= max_replacements <= MAX_REPLACEMENTS,
            "replacement authorization exceeds the allowed count")
    start, end = (datetime.fromisoformat(value) for value in (dispatch_start, dispatch_end))
    require(start.tzinfo is not None and end.tzinfo is not None and start < end, "invalid recovery dispatch window")
    (destination / "contract").mkdir(parents=True)
    for filename in ("manifest.json", *original.artifact.manifest["file_table"]):
        copyfile(original.artifact.path / filename, destination / "contract" / filename)
    copyfile(journal.path, destination / journal.path.name)
    continuation = open_run(destination, protocol=protocol)
    require(replacement_binding(Journal(continuation)) == binding, "copied continuation prefix differs")
    return publish_artifact(
        destination / AUTHORITY,
        manifest_fields={"artifact_type": "tom_baseline_replacement", "schema_version": protocol},
        files={"authorization.json": canonical_json_bytes({
            "binding": binding, "resume_source": source, "fee_cap_usd": FEE_CAPS[original.key],
            "max_replacements": max_replacements, "continuation_root": str(destination),
            "researcher_reference": researcher_reference,
            "dispatch_start": start.isoformat(), "dispatch_end": end.isoformat(),
        })})
