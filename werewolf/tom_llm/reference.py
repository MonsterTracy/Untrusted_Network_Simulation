"""离线连接原始报告和已封存的 Epoch 35 预测。"""

from werewolf.tom.final_evaluation import open_independent_test_predictions, primary_prediction_rows
from werewolf.tom_llm.common import require
from werewolf.tom_llm import selection as selection_rules
from werewolf.tom_llm.task import ROW_FIELDS

PREDICTION_SEAL = "a6e7ddecbb47f3c7798d886340a4a6f8493c9170e5f9737fee56d7bb6afb509c"


def open_reference(split_path, collection, predictions, selection, *, public_keys):
    """核验既有 Seal 与完整公开人口后，仅读入选游戏的 Test 监督。"""
    seal, binding, model, inputs, _ = open_independent_test_predictions(
        split_path, collection, predictions, PREDICTION_SEAL)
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
    expected = [tuple(row[k] for k in ROW_FIELDS) for _, _, rows in selected
                for row in rows if row["observer_alive"]]
    require(expected == public_keys, "LLM requests do not align with all selected public observations")
    primary, population = primary_prediction_rows(selected)
    return {"seal_digest": seal.manifest_digest, **model}, primary, population
