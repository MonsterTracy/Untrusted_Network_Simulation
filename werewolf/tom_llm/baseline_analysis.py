"""声明的预测 Seal 全部通过后才连接固定 Development 监督。"""

from collections import Counter

from werewolf.artifact_io import canonical_json_bytes, publish_artifact
from werewolf.tom.final_evaluation import primary_prediction_rows
from werewolf.tom_llm.common import digest, require, require_digest
from werewolf.tom_llm.evaluation import compare
from werewolf.tom_llm.experiment import VERSION, new_destination, open_run, require_development_population, row_keys
from werewolf.tom_llm.live_runner import read_predictions
from werewolf.tom_llm.model_spec import BASELINE_MODEL
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import CONDITIONS, SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import CloudSpec
from werewolf.tom_llm.reference import open_development_reference
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import SET_CONDITIONS, public_tasks

PRIMARY_COUNTS = (1456, 1063)
LOCAL_CONTRASTS = (("raw-thinking", "raw-non-thinking"), ("structured-non-thinking", "raw-non-thinking"))


def analyze_runs(sealed_runs, destination, *, split_path, collection, checkpoint, reference_path, reference_digest,
                 expected_runs=None, protocol=VERSION):
    destination = new_destination(destination)
    expected = {name: None for name in CONDITIONS} if expected_runs is None else expected_runs
    require(protocol == VERSION or protocol == SET_PROTOCOL and set(expected) == set(SET_CONDITIONS),
            "Set analysis must declare all six local Raw methods")
    require(expected and len(sealed_runs) == len(expected), "complete declared Development seals required")
    split, selection = open_selection(split_path, checkpoint=checkpoint)
    source = source_identity()
    public = list(public_games(split, collection, selection))
    models, seals, executions, efficiency, model_specs = {}, {}, {}, {}, {}
    local_bindings, mode = {}, None
    public_keys = None
    for root, seal_digest in sealed_runs.items():
        require_digest(seal_digest)
        run = open_run(root, protocol=protocol)
        record = run.record
        require(record["scope"] == "development", "smoke runs cannot enter Development analysis")
        require(record["selection"] == selection and record["source"] == source,
                "sealed Run Selection/Source does not match Development")
        name = record["run_id"]
        require(name in expected and name not in models, "undeclared or duplicate Development condition")
        cloud = isinstance(run.spec, CloudSpec)
        require(expected[name] == run.spec if cloud else expected[name] is None, "report model identity drift")
        require(mode is None or record["mode"] == mode, "cannot combine Mock and live Runs")
        mode = record["mode"]
        if not cloud:
            runtime = record["runtime"]
            binding = (run.spec.digest, record["model_evidence"],
                       runtime["environment_prefix"] if runtime else None, runtime["gpu_uuid"] if runtime else None)
            require(local_bindings.setdefault(run.spec.key, binding) == binding,
                    "local Runs disagree on model assets or runtime")
        seal, rows = read_predictions(run, seal_digest)
        if public_keys is None:
            public_keys = row_keys(run.tasks)
            require_development_population(selection, public_keys)
        history = run.spec.record()["history"] if cloud else None
        generated = [task for _, prefixes in public
                     for task in public_tasks(prefixes, condition=name, history=history, protocol=protocol)]
        require(generated == run.tasks and row_keys(rows) == public_keys, "sealed public task identity mismatch")
        models[name], seals[name], executions[name] = rows, seal.manifest_digest, record["execution"]
        model_specs[name] = {"digest": run.spec.digest, "spec": run.spec.record()}
        journal = seal.manifest["summary"]
        efficiency[name] = {
            "requests": len(rows), "planned_requests": journal["request_count"], "attempts": journal["attempts"],
            "received": journal["received"], "wall_seconds": journal.get("wall_seconds"),
            "first_dispatch_unix_ns": journal.get("first_dispatch_unix_ns"),
            "last_event_unix_ns": journal.get("last_event_unix_ns"),
            "known_billed_requests": journal.get("known_billed_requests"),
            "elapsed_seconds_sum": sum(r["elapsed_seconds"] for r in rows),
        }
        if cloud:
            efficiency[name]["returned_model_identities"] = dict(Counter(
                row["provider_response"]["model_identity"] for row in rows))
            efficiency[name]["backend_fingerprints"] = dict(Counter(
                row["provider_response"]["system_fingerprint"] for row in rows
                if row["provider_response"].get("system_fingerprint")))
        for k in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens_native", "answer_tokens_native",
                  "cached_input_tokens", "cache_write_tokens"):
            total = [r["usage"][k] for r in rows if k in r["usage"]]
            efficiency[name][k] = {"sum": sum(total) if total else None, "observed_requests": len(total)}
    require(set(models) == set(expected), "incomplete Development condition matrix")
    if mode == "live":
        from werewolf.tom_llm.deployment import baseline_root
        baseline_root(destination)
    reference, inputs, coverage = open_development_reference(
        reference_path, reference_digest, public, selection, public_keys=public_keys, source=source)
    primary, population = primary_prediction_rows(inputs)
    nu_count = sum(row["nu"] for row in population)
    require((len(primary), nu_count) == PRIMARY_COUNTS, "frozen Primary or NU population drift")
    efficiency["epoch35"] = {**reference.manifest["timing"], "device": reference.manifest["device"]}
    evidence = {"prediction_seals": seals, "epoch35_seal": reference.manifest_digest}
    deepseek = {m["spec"]["history"]: name for name, m in model_specs.items()
                if m["spec"].get("provider") == "deepseek"}
    history_contrast = ()
    if set(deepseek) == {"raw", "structured"}:
        raw, structured = (model_specs[deepseek[h]]["spec"] for h in ("raw", "structured"))
        require(all(raw[k] == structured[k] for k in raw if k not in ("run_id", "history")),
                "DeepSeek history comparison requires matching model and execution settings")
        history_contrast = ((deepseek["structured"], deepseek["raw"]),)
    contrasts = (
        *(pair for pair in LOCAL_CONTRASTS if all(name in models for name in pair)),
        *history_contrast,
        *((name, "epoch35") for name in models),
        *((name, "uniform") for name in (*models, "epoch35")),
    )
    local_binding = local_bindings.get(BASELINE_MODEL)
    result = {
        "mode": mode, "selection": selection, "source": source, **evidence,
        "execution": executions, "model_specs": model_specs,
        "model_spec_digest": local_binding[0] if local_binding else None,
        "model_asset_evidence_digest": digest(local_binding[1]) if local_binding and local_binding[1] else None,
        "local_model_asset_evidence_digests": {key: digest(binding[1]) for key, binding in local_bindings.items()
                                               if binding[1] is not None},
        "coverage": {"games": coverage["game_count"], "pre": coverage["pre_count"],
                     "public_requests_per_condition": len(public_keys),
                     "epoch35_rows": coverage["public_prediction_row_count"],
                     "primary": len(primary), "nu": nu_count, "primary_identity_digest": digest(population)},
        "efficiency": efficiency,
        **compare(primary, models, selection["game_bundles"], epoch35=True, contrasts=contrasts,
                  protocol=protocol),
    }
    return publish_artifact(destination, manifest_fields={
        "artifact_type": "tom_baseline_analysis", "schema_version": protocol,
        "scope": "development", "mode": mode, **evidence,
    }, files={"analysis.json": canonical_json_bytes(result)})
