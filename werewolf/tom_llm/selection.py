"""只按冻结父分区内的游戏身份抽样。"""

from werewolf.canonical_split import open_canonical_split
from werewolf.tom.final_evaluation import TEST_SPLIT_DIGEST
from werewolf.tom.protocol import digest_fields
from werewolf.tom_llm.common import digest, require

RULE = "classic7_tom_baseline_whole_game_selection"
DEVELOPMENT_COUNT = 30
TEST_COUNT = 150
VALIDATION_SIZE = 300
TRAINING_SIZE = 4500
TEST_SIZE = 1000
DEVELOPMENT_SEED = 1729
TEST_SEED = 1730


def select_games(game_ids, *, scope, seed, count):
    ids = tuple(game_ids)
    require(0 < count <= len(ids) and len(set(ids)) == len(ids), "invalid parent population")
    ranked = sorted(ids, key=lambda game: (digest_fields(RULE, scope, seed, game), game))
    return sorted(ranked[:count])


def open_selection(split_path, *, checkpoint=None, scope="development"):
    split = open_canonical_split(split_path, expected_digest=TEST_SPLIT_DIGEST)
    if scope == "development":
        from werewolf.tom.makto import _open_epoch35_checkpoint

        artifact = _open_epoch35_checkpoint(checkpoint)
        binding = artifact.manifest["binding"]
        holdout = binding["training_split"]
        members = {g["game_id"]: g for g in split.members("development")}
        validation = holdout["validation_game_ids"]
        training = holdout["training_game_ids"]
        require(binding["split_manifest_digest"] == split.digest
                and len(validation) == len(set(validation)) == VALIDATION_SIZE
                and len(training) == len(set(training)) == TRAINING_SIZE
                and not set(training) & set(validation)
                and set(training) | set(validation) == set(members)
                and digest(sorted(validation)) == holdout["validation_game_ids_digest"],
                "Epoch 35 Validation does not match the frozen Split")
        parent = {"checkpoint_digest": artifact.manifest_digest,
                  "validation_game_ids_digest": holdout["validation_game_ids_digest"]}
        seed, count, candidates = DEVELOPMENT_SEED, DEVELOPMENT_COUNT, validation
    else:
        require(scope == "independent_test" and checkpoint is None, "unsupported selection scope")
        members = {g["game_id"]: g for g in split.members("independent_test")}
        require(len(members) == TEST_SIZE, "incomplete Independent Test parent")
        parent = {"independent_test_identity_digest": split.manifest["independent_test_identity_digest"]}
        seed, count, candidates = TEST_SEED, TEST_COUNT, members
    games = select_games(candidates, scope=scope, seed=seed, count=count)
    return split, {
        "rule": RULE, "scope": scope, "seed": seed, "split_digest": split.digest, "parent": parent,
        "game_bundles": {g: members[g]["bundle_digest"] for g in games},
    }
