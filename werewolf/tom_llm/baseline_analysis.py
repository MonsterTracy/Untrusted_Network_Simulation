"""四份预测 Seal 全部通过后才连接固定 Development 监督。"""

from werewolf.artifact_io import canonical_json_bytes, publish_artifact
from werewolf.tom.final_evaluation import primary_prediction_rows
from werewolf.tom_llm.common import digest, require, require_digest
from werewolf.tom_llm.evaluation import compare
from werewolf.tom_llm.experiment import VERSION, new_destination, open_run, require_development_population, row_keys
from werewolf.tom_llm.live_runner import read_predictions
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import CONDITIONS
from werewolf.tom_llm.reference import open_development_reference
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import public_tasks

PRIMARY_COUNTS = (1456, 1063)
CONTRASTS = (("raw-thinking", "raw-non-thinking"), ("structured-non-thinking", "raw-non-thinking"),
             *((name, "epoch35") for name in CONDITIONS),
             *((name, "uniform") for name in (*CONDITIONS, "epoch35")))


def analyze_runs(sealed_runs, destination, *, split_path, collection, checkpoint, reference_path, reference_digest):
    destination = new_destination(destination)
    require(len(sealed_runs) == len(CONDITIONS), "three sealed Development conditions required")
    split, selection = open_selection(split_path, checkpoint=checkpoint)
    source = source_identity()
    public = list(public_games(split, collection, selection))
    models, seals, executions, efficiency = {}, {}, {}, {}
    anchor = None
    public_keys = None
    for root, expected in sealed_runs.items():
        require_digest(expected)
        run = open_run(root)
        record = run.record
        require(record["scope"] == "development", "smoke runs cannot enter Development analysis")
        require(record["selection"] == selection and record["source"] == source,
                "sealed Run Selection/Source does not match Development")
        runtime = record["runtime"]
        binding = (record["mode"], record["model_evidence"],
                   runtime["environment_prefix"] if runtime else None, runtime["gpu_uuid"] if runtime else None)
        require(anchor is None or binding == anchor, "Runs disagree on mode, model assets or runtime")
        anchor = binding
        name = record["run_id"]
        require(name not in models, "duplicate Development condition")
        seal, rows = read_predictions(run, expected)
        if public_keys is None:
            public_keys = row_keys(run.tasks)
            require_development_population(selection, public_keys)
        generated = [task for _, prefixes in public for task in public_tasks(prefixes, condition=name)]
        require(generated == run.tasks and row_keys(rows) == public_keys, "sealed public task identity mismatch")
        models[name], seals[name], executions[name] = rows, seal.manifest_digest, record["execution"]
        efficiency[name] = {"requests": len(rows), "elapsed_seconds_sum": sum(r["elapsed_seconds"] for r in rows)}
        for k in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens_native", "answer_tokens_native"):
            total = [r["usage"][k] for r in rows if k in r["usage"]]
            efficiency[name][k] = {"sum": sum(total) if total else None, "observed_requests": len(total)}
    require(set(models) == set(CONDITIONS), "incomplete Development condition matrix")
    if anchor[0] == "live":
        from werewolf.tom_llm.deployment import baseline_root
        baseline_root(destination)
    reference, inputs, coverage = open_development_reference(
        reference_path, reference_digest, public, selection, public_keys=public_keys, source=source)
    primary, population = primary_prediction_rows(inputs)
    nu_count = sum(row["nu"] for row in population)
    require((len(primary), nu_count) == PRIMARY_COUNTS, "frozen Primary or NU population drift")
    efficiency["epoch35"] = {**reference.manifest["timing"], "device": reference.manifest["device"]}
    evidence = {"prediction_seals": seals, "epoch35_seal": reference.manifest_digest}
    result = {
        "mode": anchor[0], "selection": selection, "source": source, **evidence,
        "execution": executions, "model_spec_digest": run.spec.digest,
        "model_asset_evidence_digest": digest(anchor[1]) if anchor[1] else None,
        "coverage": {"games": coverage["game_count"], "pre": coverage["pre_count"],
                     "public_requests_per_condition": len(public_keys),
                     "epoch35_rows": coverage["public_prediction_row_count"],
                     "primary": len(primary), "nu": nu_count, "primary_identity_digest": digest(population)},
        "efficiency": efficiency,
        **compare(primary, models, selection["game_bundles"], epoch35=True, contrasts=CONTRASTS),
    }
    return publish_artifact(destination, manifest_fields={
        "artifact_type": "tom_baseline_analysis", "schema_version": VERSION,
        "scope": "development", "mode": anchor[0], **evidence,
    }, files={"analysis.json": canonical_json_bytes(result)})
