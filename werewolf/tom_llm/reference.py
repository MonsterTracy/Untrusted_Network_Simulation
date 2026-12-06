"""离线连接原始报告和已封存的 Epoch 35 预测。"""

from werewolf.tom.final_evaluation import open_independent_test_predictions, primary_prediction_rows
from werewolf.tom_llm.common import require
from werewolf.tom_llm import selection as selection_rules
from werewolf.tom_llm.task import ROW_FIELDS

PREDICTION_SEAL = "a6e7ddecbb47f3c7798d886340a4a6f8493c9170e5f9737fee56d7bb6afb509c"
TEST_PREDICTION_SOURCE = "ffea5ba23968b0b8bda943b47a243831383ec42e"
TEST_PARENT_ANALYSIS = "bc471578c108a9b61666138063994e8054253107cedb17c7030b13d60e8170a8"


def open_test_public_reference(split_path, collection, predictions, selection, *, public_keys, expected):
    """核验千局预测 Seal 并返回固定子集的公开对齐结果。"""
    require(expected == PREDICTION_SEAL, "Independent Test Reference Seal mismatch")
    seal, binding, model, inputs, _ = open_independent_test_predictions(split_path, collection, predictions, expected)
    require(seal.manifest["source"]["source_revision"] == TEST_PREDICTION_SOURCE,
            "Independent Test Reference Source mismatch")
    games = selection["game_bundles"]
    sealed_games = binding["game_bundles"]
    selected_ids = selection_rules.select_games(sealed_games, scope="independent_test",
                                                seed=selection_rules.TEST_SEED, count=selection_rules.TEST_COUNT)
    require(selection["scope"] == "independent_test" and selection["rule"] == selection_rules.RULE
            and selection["seed"] == selection_rules.TEST_SEED and sorted(games) == selected_ids
            and selection["split_digest"] == binding["split_manifest_digest"]
            and selection["parent"]["independent_test_identity_digest"] == binding["independent_test_identity_digest"]
            and all(binding["game_bundles"].get(g) == v for g, v in games.items()), "Reference/Selection mismatch")
    selected = [item for item in inputs if item[0].manifest["game_id"] in games]
    matched_keys = [tuple(row[k] for k in ROW_FIELDS) for _, _, rows in selected
                    for row in rows if row["observer_alive"]]
    require(matched_keys == public_keys, "LLM requests do not align with all selected public observations")
    coverage = {"game_count": len(selected), "pre_count": sum(len(pres) for _, pres, _ in selected),
                "public_prediction_row_count": sum(len(rows) for _, _, rows in selected),
                "public_alive_row_count": len(public_keys)}
    return seal, model, selected, coverage


def open_reference(split_path, collection, predictions, selection, *, public_keys):
    """核验既有 Seal 与完整公开人口后，仅读入选游戏的 Test 监督。"""
    seal, model, selected, _ = open_test_public_reference(
        split_path, collection, predictions, selection, public_keys=public_keys, expected=PREDICTION_SEAL)
    primary, population = primary_prediction_rows(selected)
    return {"seal_digest": seal.manifest_digest, **model}, primary, population


DEVELOPMENT_PREDICTIONS = "tom_baseline_epoch35_development_predictions"
SET_EXPANSION_EPOCH35_SEAL = "64c33fa0e99df2be7c0a24569544b93464b061de68b988f2c581ec5c16c45032"


def predict_development_reference(split_path, collection, checkpoint, temporal, destination, *, device="cpu"):
    """在固定 Development 公开人口上前向后一次性封存。"""
    from time import perf_counter

    from werewolf.artifact_io import canonical_jsonl_bytes, publish_artifact
    from werewolf.tom.final_evaluation import epoch35_model_identity, epoch35_prediction_coverage, predict_epoch35_public_rows
    from werewolf.tom_llm.deployment import baseline_root
    from werewolf.tom_llm.experiment import VERSION, new_destination, require_development_population, row_keys
    from werewolf.tom_llm.multimodel import public_games, source_identity
    from werewolf.tom_llm.task import public_tasks

    destination = new_destination(destination)
    baseline_root(destination)
    require(device in ("cpu", "cuda"), "unsupported Epoch 35 device")
    source = source_identity()
    require(source["source_inventory_clean"], "Epoch 35 prediction requires committed Source")
    split, selection = selection_rules.open_selection(split_path, checkpoint=checkpoint)
    public = list(public_games(split, collection, selection))
    identity = epoch35_model_identity()
    keys = row_keys(task for _, prefixes in public for task in public_tasks(
        prefixes, condition="structured-non-thinking"))
    require_development_population(selection, keys)
    forward_seconds = []
    start = perf_counter()
    rows, pre_count = predict_epoch35_public_rows(
        public, checkpoint, temporal, identity, device=device, forward_seconds=forward_seconds)
    wall_seconds = perf_counter() - start
    require(row_keys(row for row in rows if row["observer_alive"]) == keys
            and len(forward_seconds) == pre_count, "Epoch 35 public rows or forward count drift")
    require(source_identity() == source, "Source changed during Epoch 35 prediction")
    return publish_artifact(destination, manifest_fields={
        "artifact_type": DEVELOPMENT_PREDICTIONS, "schema_version": VERSION,
        **identity, "source": source, "selection": selection,
        "game_bundles": selection["game_bundles"], "device": device,
        "coverage": epoch35_prediction_coverage(selection, pre_count, rows),
        "timing": {"forward_count": pre_count, "forward_seconds": sum(forward_seconds),
                   "model_load_and_prediction_seconds": wall_seconds},
    }, files={"predictions.jsonl": canonical_jsonl_bytes(rows)})


def open_development_reference(path, expected, public, selection, *, public_keys, source, historical_source=None):
    """只核验公开预测。监督由报告在所有方法身份通过后连接。"""
    from werewolf.artifact_io import open_artifact_envelope
    from werewolf.tom.final_evaluation import epoch35_model_identity, align_epoch35_public_predictions
    from werewolf.tom_llm.common import require_digest
    from werewolf.tom_llm.experiment import VERSION, row_keys, safe_path
    from werewolf.tom_llm.multimodel import SET_EXPANSION_REVISION, SET_HISTORICAL_REVISION, audit_set_epoch35_source

    artifact = open_artifact_envelope(safe_path(path), expected_artifact_type=DEVELOPMENT_PREDICTIONS,
                                      expected_schema_version=VERSION)
    m = artifact.manifest
    require(artifact.manifest_digest == require_digest(expected)
            and set(m["file_table"]) == {"predictions.jsonl"}, "Epoch 35 Development Seal mismatch")
    expected_fields = {**epoch35_model_identity(), "selection": selection,
                       "game_bundles": selection["game_bundles"]}
    recorded_source = m.get("source")
    allowed_sources = [source]
    if historical_source is not None:
        require(historical_source["source_revision"] == SET_HISTORICAL_REVISION, "unapproved Epoch 35 Source")
        allowed_sources.append(historical_source)
        if (type(recorded_source) is dict and recorded_source != source
                and recorded_source.get("source_revision") == SET_EXPANSION_REVISION):
            require(artifact.manifest_digest == SET_EXPANSION_EPOCH35_SEAL, "unapproved expansion Epoch 35 Seal")
            allowed_sources.append(audit_set_epoch35_source(source))
    require(all(m.get(k) == v for k, v in expected_fields.items())
            and recorded_source in allowed_sources
            and m["device"] in ("cpu", "cuda"), "Epoch 35 Development model/Selection/Source mismatch")
    inputs, coverage = align_epoch35_public_predictions(artifact, public)
    keys = row_keys(r for _, _, rows in inputs for r in rows if r["observer_alive"])
    require(keys == public_keys and m["timing"]["forward_count"] == coverage["pre_count"],
            "Epoch 35 Development public alignment mismatch")
    return artifact, inputs, coverage
