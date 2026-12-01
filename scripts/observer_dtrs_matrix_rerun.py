"""读取 Epoch 35 探索性重运行人口、账本状态及替换式评价。"""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess

from scripts import collect_games
from werewolf import cli
from werewolf.artifact_io import canonical_json_bytes, read_artifact_file, sha256_bytes
from werewolf.canonical_collection import attempt_ledger, game_bundle
from werewolf.canonical_collection.production_runtime import classic7_full_game_replay_executor
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.game_runtime import _GAMEPLAY_SOURCE_FILES, count_game_votes, gameplay_ratio, summarize_game_votes

ORIGINAL = "matrix-3wd-epoch35"
RERUN = f"{ORIGINAL}-rerun"
ORIGINAL_PLAN_DIGEST = "5501e78bfc743d0e8a5e265f07fe646f77d2b6f82ece849ae3599d30f6a76e6d"
ORIGINAL_REVISION = "b352d17d11ecfb20eed3b53326c0159e8a4ac190"
# 已审阅的重运行提交包含 Runtime 角色与 Profile 一致性检查。
RERUN_METHOD_SOURCE_REVISION = "d92a389b013ea64097fc3a107d784267cb05fff1"
METHOD_SOURCES = (*_GAMEPLAY_SOURCE_FILES, "werewolf/observer_dtrs", "werewolf/speech",
                  "werewolf/strategy/counterfactual_tom.py", "werewolf/tom/qwen3_large.py",
                  "werewolf/tom/backbone_model.py", "werewolf/tom/evaluation.py",
                  "werewolf/interventions/gameplay_server.py")
SOURCE_BINDING = "rerun_original_plan_digest"
N_RERUN = 51
SUCCESS = attempt_ledger.TerminalOutcome.CANONICAL_SUCCESS


@dataclass(frozen=True)
class Collection:
    path: Path
    plan: attempt_ledger.CollectionPlan
    ledger: attempt_ledger.AttemptLedgerState
    method: dict


def read_collection(root, identity):
    path = cli._artifact_path(root, identity, "canonical")
    plan = attempt_ledger.load_collection_plan(path)
    ledger = attempt_ledger.validate_attempt_ledger(path / "attempt_ledger", plan)
    stored = collect_games.read_json(cli._artifact_path(root, path / "speech-method.json"))
    digest = stored.pop("plan_digest")
    if (digest != plan.plan_digest or plan.collection_id != identity
            or sha256_bytes(canonical_json_bytes(stored)) != dict(plan.environment_provenance)["speech_method_sha256"]):
        raise ValueError("发言方法记录与 Collection Plan 不符")
    return Collection(path, plan, ledger, stored)


def archived_winner(collection, terminal, claim, scene):
    bundle = game_bundle.open_split_game_bundle(collection.path, collection.plan, {
        "game_id": terminal.canonical_game_bundle_id, "bundle_digest": terminal.canonical_game_bundle_digest,
        "seed": terminal.seed, "ordinal": terminal.ordinal, "attempt_id": terminal.attempt_id,
        "claim_record_digest": claim.record_digest,
    })
    private = json.loads(read_artifact_file(bundle, "private/private_replay_evidence.json"))
    check_roles(private["role_assignment"], scene)
    profiles = private["runtime_configuration"]["agent_config"]["all_candidates"]
    if {p["profile_name"] for p in profiles} != set(scene["seat_profiles"]):
        raise ValueError(f"封存 Profile 配置与父场景不符：{scene['scenario_id']}")
    return private["replay_inputs"]["winner"]


def check_roles(roles, scene):
    if dict(roles) != dict(zip(PLAYER_IDS, scene["roles"], strict=True)):
        raise ValueError(f"显式角色与父场景不符：{scene['scenario_id']}")


def original_selection(root, parent):
    """用正式 Replay 汇总与已销账的真实胜者共同确定替换人口。"""
    original = read_collection(root, ORIGINAL)
    plan, ledger = original.plan, original.ledger
    scenarios = parent["scenarios"]
    if (plan.plan_digest != ORIGINAL_PLAN_DIGEST or plan.source_revision != ORIGINAL_REVISION
            or dict(plan.environment_provenance)["historical_scenario_plan_digest"] != parent["plan_sha256"]
            or plan.ordered_seed_pool != tuple(s["seed"] for s in scenarios)
            or len(ledger.terminals) != len(scenarios)):
        raise ValueError("正式原始实验、父场景或关账人口身份不符")
    summary = collect_games.read_json(cli._artifact_path(root, f"operator/{ORIGINAL}-summary.json"))
    if (summary["method_identity"] != {"plan_digest": plan.plan_digest, **original.method}
            or summary["replay_failed"] != 0 or summary["valid_results"] != len(summary["games"])
            or (summary["planned"], summary["replay_passed"], summary["execution_failed"]) != (210, 204, 6)):
        raise ValueError("原始正式 Replay 汇总与当前任务不符")
    saved = {g["ordinal"]: (g["seed"], g["winner"]) for g in summary["games"]}
    if len(saved) != len(summary["games"]):
        raise ValueError("原始正式汇总存在重复场景")

    chosen = {}
    counts = Counter()
    for terminal in sorted(ledger.terminals, key=lambda t: t.ordinal):
        i = terminal.ordinal
        scene = scenarios[i]
        if terminal.outcome is SUCCESS:
            winner = archived_winner(original, terminal, ledger.claims[i], scene)
            if saved.pop(i, None) != (terminal.seed, winner):
                raise ValueError(f"正式汇总与封存胜者不符：{scene['scenario_id']}")
            reason = winner
        else:
            reason = terminal.outcome.value
        counts[reason] += 1
        if reason != "Werewolf":
            chosen[i] = {**scene, "original_ordinal": i, "original_outcome": reason}
    if saved or counts != {"Werewolf": 159, "Villager": 45, "canonical_failure": 6}:
        raise ValueError("原始正式结果未恢复为 159 狼胜、45 好人胜、6 执行失败")
    return original, chosen


def identity_differences(original, rerun, path):
    if isinstance(original, dict) and isinstance(rerun, dict):
        for key in sorted(original.keys() | rerun.keys()):
            field = f"{path}.{key}"
            if key not in original:
                yield f"{field} 原值=<缺失>, 新值={rerun[key]!r}"
            elif key not in rerun:
                yield f"{field} 原值={original[key]!r}, 新值=<缺失>"
            else:
                yield from identity_differences(original[key], rerun[key], field)
    elif canonical_json_bytes(original) != canonical_json_bytes(rerun):
        # 元组与数组写入同一套冻结 JSON 表示，数值与顺序仍逐值核对。
        yield f"{path} 原值={original!r}, 新值={rerun!r}"


def check_runtime(original, method, provenance, *, source_revision):
    """允许操作入口提交变化，要求游戏、LLM 与 ToM 运行合同一致。"""
    def comparable(record):
        tom = record.get("final_tom")
        if not isinstance(tom, dict) or not isinstance(tom.get("loader_source"), dict):
            return record
        loader = {k: v for k, v in tom["loader_source"].items() if k != "checkout_revision"}
        return {**record, "final_tom": {**tom, "loader_source": loader}}

    # 原正式 CLI 使用已锚定的策略默认值 optimize=True，旧记录没有单独保存该字段。
    expected_method = {"optimize": True, **comparable(original.method)}
    mismatches = list(identity_differences(expected_method, comparable(method), "method"))
    instance_fields = {"speech_method_sha256", "seed_pool_size", "target_success_count", SOURCE_BINDING}
    old_env = {k: v for k, v in dict(original.plan.environment_provenance).items() if k not in instance_fields}
    new_env = {k: v for k, v in provenance.items() if k not in instance_fields}
    mismatches.extend(identity_differences(old_env, new_env, "environment_provenance"))
    if mismatches:
        raise ValueError("重运行科研方法身份不同：" + "；".join(mismatches))
    changed = subprocess.check_output(
        ["git", "--no-optional-locks", "diff", "--name-only", "--no-renames",
         RERUN_METHOD_SOURCE_REVISION, source_revision, "--", *METHOD_SOURCES],
        cwd=collect_games.REPOSITORY, text=True,
    ).splitlines()
    if changed:
        raise ValueError(f"重运行科研源码不同（{RERUN_METHOD_SOURCE_REVISION} → {source_revision}）：{changed}")


def status(root):
    path = cli._artifact_path(root, RERUN, "canonical")
    if not (path / "attempt_ledger").is_dir() or not (path / "collection_plan.json").is_file():
        return {"planned": N_RERUN, "started": 0, "closed": 0, "not_started": N_RERUN}
    collection = read_collection(root, RERUN)
    ledger = collection.ledger
    outcomes = Counter(t.outcome.value for t in ledger.terminals)
    claim = ledger.open_claim
    return {"planned": len(collection.plan.ordered_seed_pool), "started": len(ledger.claims),
            "closed": len(ledger.terminals), "not_started": len(collection.plan.ordered_seed_pool) - len(ledger.claims),
            "outcomes": dict(outcomes), "open_seed": claim.seed if claim else None,
            "open_started_at": claim.claim_timestamp_utc if claim else None}


def combined_summary(parent, original, chosen, rerun, replay):
    if (rerun.plan.ordered_seed_pool != tuple(scene["seed"] for scene in chosen.values())
            or len(rerun.ledger.terminals) != len(chosen)
            or dict(rerun.plan.environment_provenance).get(SOURCE_BINDING) != original.plan.plan_digest):
        raise ValueError("重运行须以指定顺序完成全部 51 场，合并人口不能跳过失败或未结案场景")
    check_runtime(original, rerun.method, dict(rerun.plan.environment_provenance),
                  source_revision=rerun.plan.source_revision)
    sources = {}
    for collection in (original, rerun):
        sources[collection.plan.collection_id] = {t.seed: t for t in collection.ledger.terminals}
    rows, counts = [], []
    for i, scene in enumerate(parent["scenarios"]):
        collection = rerun if i in chosen else original
        terminal = sources[collection.plan.collection_id][scene["seed"]]
        claim = collection.ledger.claims[terminal.ordinal]
        row = {"original_ordinal": i, "scenario_id": scene["scenario_id"], "seed": scene["seed"],
               "original_outcome": chosen[i]["original_outcome"] if i in chosen else "Werewolf",
               "source_collection": collection.plan.collection_id, "source_ordinal": terminal.ordinal,
               "attempt_id": terminal.attempt_id, "terminal_record_digest": terminal.record_digest,
               "bundle_digest": terminal.canonical_game_bundle_digest, "failure_evidence_digest": terminal.failure_evidence_digest,
               "ledger_outcome": terminal.outcome.value, "winner": None, "replay_passed": False,
               "wall_seconds": (datetime.fromisoformat(terminal.terminal_timestamp_utc.replace("Z", "+00:00"))
                                - datetime.fromisoformat(claim.claim_timestamp_utc.replace("Z", "+00:00"))).total_seconds()}
        if terminal.outcome is SUCCESS:
            path = collection.path / "games" / terminal.canonical_game_bundle_id
            try:
                bundle = game_bundle.validate_canonical_game_bundle(
                    path, plan=collection.plan, claim=claim, replay_executor=replay)
            except (OSError, ValueError) as error:
                row["replay_error"] = str(error)
            else:
                if bundle.manifest_digest != terminal.canonical_game_bundle_digest:
                    raise ValueError(f"Replay Bundle 与 Attempt Ledger 不符：{terminal.attempt_id}")
                private = bundle.private_replay_evidence
                check_roles(private.role_assignment, scene)
                row.update(winner=private.replay_inputs.to_value()["winner"], replay_passed=True)
                counts.append(count_game_votes(bundle.public_event_stream, dict(private.role_assignment)))
        rows.append(row)

    votes = summarize_game_votes(counts)
    outcomes = Counter(r["winner"] for r in rows if r["replay_passed"])
    return {"method": "Ours", "scope": "exploratory_outcome_selected_scene_replacement",
            "parent_plan_digest": parent["plan_sha256"], "original_plan_digest": original.plan.plan_digest,
            "rerun_plan_digest": rerun.plan.plan_digest, "planned": len(rows), "valid_results": len(counts),
            "wolf_wins": outcomes["Werewolf"], "villager_wins": outcomes["Villager"],
            "execution_failed": sum(r["ledger_outcome"] != SUCCESS.value for r in rows),
            "replay_failed": sum("replay_error" in r for r in rows),
            "valid_coverage": gameplay_ratio(len(counts), len(rows)),
            "table6": {"WWR": gameplay_ratio(outcomes["Werewolf"], len(counts)), "WER": votes["wolf_exile_rate"],
                       **{k: votes[k] for k in ("AVR", "VPR", "WVS", "D1WER", "GMR")}},
            "scenarios": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "status", "merge"))
    parser.add_argument("--storage-profile", type=Path, default=collect_games.STORAGE)
    args = parser.parse_args(argv)
    root = cli._storage_root(args.storage_profile)
    if args.command == "status":
        print(json.dumps(status(root), ensure_ascii=False))
        return
    parent = collect_games.historical_scenarios(cli._artifact_path(root, "werewolf-baseline/formal/scenarios.json"))
    original, chosen = original_selection(root, parent)
    if args.command == "select":
        print(json.dumps(list(chosen.values()), ensure_ascii=False, indent=2))
        return
    output = cli._artifact_path(root, f"operator/{RERUN}-combined-summary.json")
    if output.exists():
        raise FileExistsError(output)
    rerun = read_collection(root, RERUN)
    replay = classic7_full_game_replay_executor(cli._runtime(collect_games.RUNTIME))
    result = combined_summary(parent, original, chosen, rerun, replay)
    from werewolf.interventions.gameplay import write_once

    write_once(output, result)
    print(json.dumps({"path": str(output), **{k: v for k, v in result.items() if k != "scenarios"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
