"""重运行只替换指定场景，并保留新尝试的失败。"""

from pathlib import Path
from types import SimpleNamespace as Record
from unittest.mock import Mock

import pytest

from scripts import observer_dtrs_matrix_rerun as rerun
from werewolf.canonical_collection.attempt_ledger import TerminalOutcome
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.game_runtime import _VOTE_FIELDS


def scene(seed):
    return {"scenario_id": f"scenario-{seed}", "seed": seed,
            "roles": ["Werewolf", "Werewolf", "Seer", "Witch", "Villager", "Villager", "Villager"],
            "seat_profiles": ["baseline-wolf"] * 2 + ["local_qwen"] * 5}


def collection(identity, results, provenance=()):
    terminals = tuple(Record(seed=seed, ordinal=i, outcome=outcome, attempt_id=f"{identity}-{i}",
                             canonical_game_bundle_id=f"game-{seed}", canonical_game_bundle_digest=f"bundle-{seed}",
                             terminal_timestamp_utc="2026-12-01T00:01:00Z", record_digest=f"terminal-{seed}",
                             failure_evidence_digest="failure" if outcome != rerun.SUCCESS else None)
                      for i, (seed, outcome) in enumerate(results))
    return rerun.Collection(Path("/data") / identity,
        Record(collection_id=identity, plan_digest=identity, source_revision=rerun.ORIGINAL_REVISION,
               environment_provenance=provenance, ordered_seed_pool=tuple(t.seed for t in terminals)),
        Record(terminals=terminals, claims=tuple(Record(claim_timestamp_utc="2026-12-01T00:00:00Z")
                                               for _ in terminals)), {"arm": "3wd"})


def test_only_original_losses_and_failures_are_selected_in_parent_order(monkeypatch):
    seeds = [2*i for i in range(210, 0, -1)]
    parent = {"plan_sha256": "parent", "scenarios": [scene(seed) for seed in seeds]}
    results = [(seed, TerminalOutcome.CANONICAL_FAILURE if i % 35 == 0 else rerun.SUCCESS)
               for i, seed in enumerate(seeds)]
    losses = set(range(1, 46)) - {35} | {46}
    orig = collection(rerun.ORIGINAL, results, {"historical_scenario_plan_digest": "parent"})
    games = [{"ordinal": t.ordinal, "seed": t.seed,
              "winner": "Villager" if t.ordinal in losses else "Werewolf"}
             for t in orig.ledger.terminals if t.outcome is rerun.SUCCESS]
    summary = {"planned": 210, "replay_passed": 204, "replay_failed": 0, "execution_failed": 6,
               "valid_results": 204, "games": games, "method_identity": {"plan_digest": rerun.ORIGINAL, **orig.method}}
    monkeypatch.setattr(rerun, "ORIGINAL_PLAN_DIGEST", rerun.ORIGINAL)
    monkeypatch.setattr(rerun, "read_collection", lambda *args: orig)
    monkeypatch.setattr(rerun.cli, "_artifact_path", lambda *args: Path("summary"))
    monkeypatch.setattr(rerun.collect_games, "read_json", lambda _: summary)
    monkeypatch.setattr(rerun, "archived_winner",
                        lambda _, t, *args: "Villager" if t.ordinal in losses else "Werewolf")
    _, chosen = rerun.original_selection(Path("/data"), parent)
    assert list(chosen) == sorted(losses | set(range(0, 210, 35)))
    assert len(chosen) == 51
    assert [s["seat_profiles"] for s in chosen.values()] == [parent["scenarios"][i]["seat_profiles"] for i in chosen]
    games[0]["winner"] = "Werewolf"
    with pytest.raises(ValueError, match="封存胜者"):
        rerun.original_selection(Path("/data"), parent)


def test_combined_replays_only_current_sources(monkeypatch):
    parent = {"plan_sha256": "parent", "scenarios": [scene(seed) for seed in (10, 20, 30, 40)]}
    chosen = {i: {**parent["scenarios"][i], "original_outcome": outcome}
              for i, outcome in ((1, "Villager"), (2, "canonical_failure"), (3, "Villager"))}
    orig = collection(rerun.ORIGINAL, [(10, rerun.SUCCESS), (20, rerun.SUCCESS),
                                      (30, TerminalOutcome.CANONICAL_FAILURE), (40, rerun.SUCCESS)])
    again = collection(rerun.RERUN, [(20, TerminalOutcome.CANONICAL_FAILURE), (30, rerun.SUCCESS),
                                   (40, rerun.SUCCESS)], {rerun.SOURCE_BINDING: orig.plan.plan_digest})
    replays = []

    def verify(path, *, plan, claim, replay_executor):
        seed = int(path.name.split("-")[-1])
        replays.append((plan.collection_id, seed))
        if seed == 40:
            raise ValueError("replay diverged")
        private = Record(role_assignment=dict(zip(PLAYER_IDS, scene(seed)["roles"])),
                         replay_inputs=Record(to_value=lambda: {"winner": "Werewolf" if seed == 10 else "Villager"}))
        return Record(manifest_digest=f"bundle-{seed}", private_replay_evidence=private, public_event_stream=seed)

    monkeypatch.setattr(rerun, "check_runtime", Mock())
    monkeypatch.setattr(rerun.game_bundle, "validate_canonical_game_bundle", verify)
    monkeypatch.setattr(rerun, "count_game_votes", lambda seed, roles: dict.fromkeys(_VOTE_FIELDS, 0)
                        | {"wolf_participations": 2, "wolf_votes_received": seed // 10})
    result = rerun.combined_summary(parent, orig, chosen, again, replay=None)
    assert replays == [(rerun.ORIGINAL, 10), (rerun.RERUN, 30), (rerun.RERUN, 40)]
    assert [r["seed"] for r in result["scenarios"]] == [10, 20, 30, 40]
    assert [r["original_outcome"] for r in result["scenarios"]] == [
        "Werewolf", "Villager", "canonical_failure", "Villager"]
    assert result["valid_results"] == 2 and result["execution_failed"] == result["replay_failed"] == 1
    assert result["wolf_wins"] == result["villager_wins"] == 1
    assert result["table6"]["AVR"] == {"numerator": 4, "denominator": 4, "value": 1}
    with pytest.raises(ValueError, match="指定顺序"):
        rerun.combined_summary(parent, orig, dict(reversed(list(chosen.items()))), again, replay=None)


def test_rerun_checks_frozen_method_and_runtime():
    fields = ("configured_call_limit", "runtime_config_sha256", "serve_config_sha256", "model_manifest_sha256",
              "hf_revision", "served_model_name", "model_path")
    provenance = {key: "same" for key in fields}
    orig = collection(rerun.ORIGINAL, [], provenance)
    orig.method["final_tom"] = {"loader_source": {"checkout_revision": "old"}, "capsule_digest": "capsule"}
    method = {**orig.method, "optimize": True,
              "final_tom": {"loader_source": {"checkout_revision": "new"}, "capsule_digest": "capsule"}}
    source = rerun.RERUN_METHOD_SOURCE_REVISION
    rerun.check_runtime(orig, method, provenance, source_revision=source)
    with pytest.raises(ValueError, match="serve_config_sha256"):
        rerun.check_runtime(orig, method, {**provenance, "serve_config_sha256": "changed"}, source_revision=source)
    with pytest.raises(ValueError, match="werewolf/canonical_collection/production_runtime.py"):
        rerun.check_runtime(orig, method, provenance, source_revision=rerun.ORIGINAL_REVISION)
    method["final_tom"]["capsule_digest"] = "changed"
    with pytest.raises(ValueError, match=r"method\.final_tom\.capsule_digest 原值='capsule', 新值='changed'"):
        rerun.check_runtime(orig, method, provenance, source_revision=source)


@pytest.fixture
def archived_and_live_method():
    orig = collection(rerun.ORIGINAL, [], {"configured_call_limit": "1000"})
    orig.method.update(method="matrix_social_intervention", seed_namespace=None,
                       final_tom={"loader_source": {"checkout_revision": rerun.ORIGINAL_REVISION},
                                  "model_sha256": "weight-sha", "runtime": {"torch_threads": 1}},
                       probability_source={"probability_manifest_digest": "e1"},
                       teammate_manifest_digest="mate", six_risk_manifest_digest="risk",
                       dual_thresholds=[0.1529267257237033, 0.850886023813622],
                       single_thresholds=[0.11817947012877471, 0.5129796420414998])
    live = {**orig.method, "optimize": True, "final_tom": {**orig.method["final_tom"],
            "loader_source": {"checkout_revision": "next"}},
            "dual_thresholds": tuple(orig.method["dual_thresholds"]),
            "single_thresholds": tuple(orig.method["single_thresholds"])}
    return orig, live


def test_rerun_accepts_live_thresholds_against_archived_method(archived_and_live_method):
    orig, live = archived_and_live_method
    rerun.check_runtime(orig, live, {"configured_call_limit": "1000", rerun.SOURCE_BINDING: rerun.ORIGINAL},
                       source_revision=rerun.RERUN_METHOD_SOURCE_REVISION)


@pytest.mark.parametrize("path,value", [
    ("arm", "map-2wd"), ("optimize", False), ("dual_thresholds", (0.2, 0.8)),
    ("single_thresholds", (0.2, 0.8)), ("final_tom.model_sha256", "different"),
    ("final_tom.runtime.torch_threads", 2), ("probability_source.probability_manifest_digest", "different"),
    ("teammate_manifest_digest", "different"), ("six_risk_manifest_digest", "different"),
])
def test_live_method_parameter_changes_are_rejected(archived_and_live_method, path, value):
    from copy import deepcopy

    orig, live = archived_and_live_method
    live = deepcopy(live)
    target = live
    *parents, field = path.split(".")
    for part in parents:
        target = target[part]
    target[field] = value
    with pytest.raises(ValueError) as error:
        rerun.check_runtime(orig, live, {"configured_call_limit": "1000"},
                           source_revision=rerun.RERUN_METHOD_SOURCE_REVISION)
    assert f"method.{path} 原值=" in str(error.value)


def test_campaign_passes_the_same_selected_scenes_to_plan_and_runtime(tmp_path, monkeypatch):
    import json

    from werewolf import backends
    from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
    from werewolf.interventions import gameplay_server

    operator = rerun.collect_games
    scenarios = [scene(seed) for seed in range(200, 80, -1)]
    chosen = {i: scenarios[i] for i in range(0, 102, 2)}
    parent = {"plan_sha256": "parent", "scenarios": scenarios, "default_profile": "local_qwen"}
    source = collection(rerun.ORIGINAL, [])
    campaign = tmp_path / "campaign.json"
    campaign.write_text(json.dumps({"collection_id": rerun.RERUN, "target_games": 51,
                                   "seed_pool_size": 51, "call_limit": 1000}))
    monkeypatch.setattr(operator.cli, "_storage_root", lambda _: tmp_path)
    monkeypatch.setattr(operator, "historical_scenarios", lambda _: parent)
    monkeypatch.setattr(rerun, "original_selection", lambda *args: (source, chosen))
    monkeypatch.setattr(rerun, "check_runtime", Mock())
    monkeypatch.setattr(operator, "clean_head", lambda: "b" * 40)
    monkeypatch.setattr(operator, "live_preflight", Mock())
    monkeypatch.setattr(backends, "load_named_backends", lambda *args, **kwargs: {})
    runtime_digest = sha256_bytes(canonical_json_bytes(operator.cli._runtime(operator.RUNTIME)))
    monkeypatch.setattr(operator, "inspect_inputs", lambda: ({
        "runtime_config_sha256": runtime_digest, "serve_config_sha256": "serve", "model_manifest_sha256": "weights",
        "hf_revision": "revision", "served_model_name": "qwen35-9b",
    }, "mock"))
    execute = Mock(return_value=Record(collection_directory=tmp_path, ledger_state=Record(
        claims=(), terminals=(), target_reached=True)))
    monkeypatch.setattr(gameplay_server, "execute_three_way_games", execute)
    operator.run_campaign(campaign, baseline_plan=tmp_path / "historical.json",
                          online_policy=(object(), {"arm": "3wd"}), rerun_original=True)
    scheduled = execute.call_args.kwargs
    assert scheduled["scenarios"] == tuple(chosen.values())
    assert scheduled["plan"].ordered_seed_pool == tuple(s["seed"] for s in chosen.values())
    assert dict(scheduled["plan"].environment_provenance)[rerun.SOURCE_BINDING] == source.plan.plan_digest
