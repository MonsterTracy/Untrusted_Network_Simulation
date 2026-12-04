import pytest

from werewolf.tom_llm import selection
from werewolf.tom_llm.common import digest


def test_whole_game_sampling_has_fixed_seed_order_and_population():
    games = [f"game-{i:04d}" for i in range(1000)]
    select = selection.select_games
    selected = select(games, scope="independent_test", seed=1730, count=150)
    assert len(selected) == len(set(selected)) == 150
    assert selected == select(reversed(games), scope="independent_test", seed=1730, count=150)
    assert selected != select(games, scope="independent_test", seed=1729, count=150)
    assert selected != select(games, scope="development", seed=1730, count=150)
    with pytest.raises(ValueError, match="population"):
        select([games[0]] * 3, scope="development", seed=1729, count=2)


def test_only_checkpoint_validation_games_qualify(development, monkeypatch):
    path = development.split.artifact.path
    _, dev = selection.open_selection(path, checkpoint="manifest-only")
    chosen = selection.select_games(development.validation, scope="development", seed=1729, count=3)
    assert list(dev["game_bundles"]) == chosen
    monkeypatch.setattr(selection, "TEST_SIZE", 1)
    monkeypatch.setattr(selection, "TEST_COUNT", 1)
    _, test = selection.open_selection(path, scope="independent_test")
    assert set(test["game_bundles"]) == {g["game_id"] for g in development.split.members("independent_test")}
    assert test["seed"] == 1730 and not set(dev["game_bundles"]) & set(test["game_bundles"])


def test_foreign_game_or_untrusted_split_is_rejected(development):
    path = development.split.artifact.path
    holdout = development.checkpoint.manifest["binding"]["training_split"]
    holdout["validation_game_ids"][0] = development.split.members("independent_test")[0]["game_id"]
    holdout["validation_game_ids_digest"] = digest(sorted(holdout["validation_game_ids"]))
    with pytest.raises(ValueError, match="Validation does not match"):
        selection.open_selection(path, checkpoint="manifest-only")
