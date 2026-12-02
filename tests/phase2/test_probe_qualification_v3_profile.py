"""Frozen V3 registration and full-pool guards, without server/model assembly."""

import hashlib
from pathlib import Path

import pytest

from scripts import collect_games as collection
from werewolf.interventions.online import plan as online_plan


ROOT = Path(__file__).resolve().parents[2]
EXCLUSION_DIGESTS = {
    "phase2-online-terminal-pilot-v1-game-plan.json":
        "add3fe53054d9b89b6c6570b585bce13070f010dcf2e28a40a4671fcd713c64b",
    "phase2-online-probe-qualification-v1-game-plan.json":
        "4719b85665febcb47479a594f13c00940a6636061ebe9410c4b68391be4bda6e",
    "phase2-online-probe-qualification-v2-game-plan.json":
        "ef8e2d0d239f3e0d98ef84ed44c51d3cbceb80b4ddacee5b52fff6a7ac0bd151",
}


def test_v3_freezes_new_identity_seed_budget_paths_and_prior_plan_digests():
    profile = online_plan.read_json(ROOT / "configs/phase2/online-probe-qualification-v3.json")
    v2 = online_plan.read_json(ROOT / "configs/phase2/online-probe-qualification-v2.json")
    assert profile["pilot_id"] == "paper-phase2-online-probe-qualification-v3"
    payload = (profile["pilot_id"] + ":assignment").encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)
    assert profile["assignment_seed"] == seed == 6288282358363007265
    assert profile["target_assignment_count"] == 20
    assert profile["max_games_attempted"] == 80
    assert profile["planning_status"] == "FROZEN"
    assert profile["estimator_eligible"] is False
    assert profile["probe_protocol_digest"] == v2["probe_protocol_digest"]
    for field in ("plan", "game_plan", "work_directory", "destination"):
        assert profile[field] == v2[field].replace("qualification-v2", "qualification-v3")
    assert {Path(item["path"]).name: item["plan_digest"]
            for item in profile["excluded_game_plans"]} == EXCLUSION_DIGESTS


@pytest.mark.parametrize(("version", "expected_digest"), (
    ("v1", "bdb9c239291752931fa37617fd72076569cd39122287b2862f2bf8f6f4d955c7"),
    ("v2", "77db9c5eb54602ac4faa0d6a410b1adf7a162879a89e33da5f187516b532ee45"),
))
def test_historical_qualification_profiles_remain_byte_identical(version, expected_digest):
    path = ROOT / f"configs/phase2/online-probe-qualification-{version}.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_digest


def test_v3_is_disjoint_from_all_prior_planned_pools_using_production_derivation():
    pools = {}
    for version in ("v1", "v2", "v3"):
        profile = online_plan.read_json(ROOT / f"configs/phase2/online-probe-qualification-{version}.json")
        pools[version] = set(collection.derive_seed_pool(
            profile["pilot_id"], profile["max_games_attempted"]))
        assert len(pools[version]) == 80
    assert pools["v3"].isdisjoint(pools["v1"])
    assert pools["v3"].isdisjoint(pools["v2"])
    assert pools["v1"].isdisjoint(pools["v2"])
    terminal = online_plan.read_json(ROOT / "configs/phase2/online-terminal-pilot-formal-v1.json")
    terminal_pool = set(collection.derive_seed_pool(terminal["pilot_id"], terminal["max_games_attempted"]))
    assert len(terminal_pool) == 240
    # Static frozen-convention check only; no actual server plan is available
    # here, so the excluded plan's digest must still be verified at admission.
    assert pools["v3"].isdisjoint(terminal_pool)


def test_formal_freezes_v3_provenance_and_operational_cap():
    formal = online_plan.read_json(ROOT / "configs/phase2/online-probe-formal-v1.json")
    v3 = online_plan.read_json(ROOT / "configs/phase2/online-probe-qualification-v3.json")
    assert formal["target_assignment_count"] == 200
    assert formal["assignment_seed"] == 6449283966833280907
    assert formal["max_games_attempted"] == formal["target_assignment_count"] * (
        v3["max_games_attempted"] // v3["target_assignment_count"]) == 800
    assert formal["planning_status"] == "FROZEN"
    assert formal["probe_qualification"] == {
        "artifact": v3["destination"],
        "run_inputs": str(Path(v3["work_directory"]) / "run_inputs.json"),
        "manifest_digest": "927dddc2d48d42bca2cb48034b748803e9a0086b0154aa977f26fd021f1ab069",
        "inputs_digest": "3c7e6f3c7065aa7b345c9478ffbe3b1c1407a4e5b8c20459538bcda413df5aca",
    }
    assert {Path(item["path"]).name: item["plan_digest"]
            for item in formal["excluded_game_plans"]} == EXCLUSION_DIGESTS


def test_formal_full_frozen_pool_is_disjoint_from_terminal_and_v1_v2_v3():
    formal = online_plan.read_json(ROOT / "configs/phase2/online-probe-formal-v1.json")
    pool = set(collection.derive_seed_pool(formal["pilot_id"], formal["max_games_attempted"]))
    assert len(pool) == 800
    for relative in ("online-terminal-pilot-formal-v1.json",
                     "online-probe-qualification-v1.json",
                     "online-probe-qualification-v2.json",
                     "online-probe-qualification-v3.json"):
        old = online_plan.read_json(ROOT / "configs/phase2" / relative)
        old_pool = set(collection.derive_seed_pool(old["pilot_id"], old["max_games_attempted"]))
        assert pool.isdisjoint(old_pool), relative
