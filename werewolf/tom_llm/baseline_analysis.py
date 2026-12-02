"""在所有响应封存并核对公开身份后才连接 Development 监督。"""

from itertools import product

from werewolf.artifact_io import canonical_json_bytes, publish_artifact
from werewolf.tom.final_evaluation import primary_prediction_rows
from werewolf.tom_llm.common import digest, require, require_digest
from werewolf.tom_llm.evaluation import compare
from werewolf.tom_llm.experiment import VERSION, open_run, row_keys, safe_path
from werewolf.tom_llm.live_runner import read_predictions
from werewolf.tom_llm.multimodel import public_games, source_identity
from werewolf.tom_llm.prompt import HISTORIES, OUTPUTS
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import ROW_FIELDS, public_tasks


def analyze_runs(sealed_runs, destination, *, split_path, collection, checkpoint):
    """四种条件使用同一可信分区、全量任务和游戏排序。"""
    destination = safe_path(destination)
    require(not destination.exists(), "new Analysis directory required")
    require(len(sealed_runs) == len(HISTORIES) * len(OUTPUTS), "four sealed conditions required")
    split, selection = open_selection(split_path, checkpoint=checkpoint)
    source = source_identity()
    conditions = {}
    seals = {}
    tasks = {}
    anchor = None
    for root, expected in sealed_runs.items():
        require_digest(expected)
        run = open_run(root)
        require(run.record["selection"] == selection and run.record["source"] == source,
                "sealed Run Selection/Source does not match Development")
        runtime = run.record["runtime"]
        binding = (run.record["mode"], run.record["model_evidence"],
                   runtime["environment_prefix"] if runtime else None,
                   runtime["gpu_uuid"] if runtime else None)
        require(anchor is None or binding == anchor, "Runs disagree on mode, model assets or runtime")
        anchor = binding
        name = run.record["history"], run.record["output"]
        require(name not in conditions, "duplicate history/output condition")
        seal, conditions[name] = read_predictions(run, expected)
        seals["/".join(name)] = seal.manifest_digest
        tasks[name] = run.tasks
    require(set(conditions) == set(product(HISTORIES, OUTPUTS)), "incomplete condition matrix")
    mode = anchor[0]
    if mode == "live":
        from werewolf.tom_llm.deployment import baseline_root
        baseline_root(destination)

    inputs = [(bundle, prefixes, []) for bundle, prefixes in public_games(split, collection, selection)]
    public_count = 0
    for history, output in product(HISTORIES, OUTPUTS):
        aligned = []
        for _, prefixes, rows in inputs:
            generated = list(public_tasks(prefixes, history=history, output=output))
            aligned.extend(generated)
            if not rows:
                rows.extend({key: t[key] for key in ROW_FIELDS} | {"observer_alive": True}
                            for t in generated)
        require(aligned == tasks[history, output], "sealed requests do not match the complete Canonical public PRE")
        require(row_keys(conditions[history, output]) == row_keys(aligned), "prediction identity mismatch")
        public_count = len(aligned)

    primary, population = primary_prediction_rows(inputs)
    models = {f"{h}/{o}": conditions[h, o] for h, o in product(HISTORIES, OUTPUTS)}
    result = {
        "mode": mode, "selection": selection, "prediction_seals": seals, "source": source,
        "model_spec_digest": run.spec.digest, "model_asset_evidence_digest": digest(anchor[1]) if anchor[1] else None,
        "coverage": {"games": len(inputs), "pre": sum(len(prefixes) for _, prefixes, _ in inputs),
                     "public_requests_per_condition": public_count, "primary": len(primary),
                     "nu": sum(row["nu"] for row in population), "primary_identity_digest": digest(population)},
        **compare(primary, models, selection["game_bundles"]),
    }
    return publish_artifact(destination, manifest_fields={
        "artifact_type": "tom_baseline_analysis", "schema_version": VERSION,
        "scope": "development", "mode": mode, "prediction_seals": seals,
    }, files={"analysis.json": canonical_json_bytes(result)})
