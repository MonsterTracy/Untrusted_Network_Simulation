"""从正式 Canonical 终态账本封存 Arch-M 配对结果。"""

from collections import Counter
from datetime import datetime
from hashlib import file_digest
from itertools import combinations
import json

import numpy as np

from werewolf.artifact_io import canonical_json_bytes, open_artifact_envelope, read_artifact_file, sha256_bytes
from werewolf.canonical_collection.attempt_ledger import TerminalOutcome
from werewolf.canonical_collection.game_bundle import (
    CANONICAL_GAME_BUNDLE_ARTIFACT_TYPE, CANONICAL_GAME_BUNDLE_SCHEMA_VERSION, _history_from_records,
)
from werewolf.canonical_collection.public_history import PLAYER_IDS, PublicPhase
from werewolf.game_runtime import count_game_votes, gameplay_ratio, summarize_game_votes
from werewolf.observer_dtrs.matrix_planner import M3_ARMS, M3_INTERNAL_SYMBOLS
from werewolf.tom.protocol import bootstrap_indices


BOOTSTRAP_SEED = 1729
BOOTSTRAP_DRAWS = 10_000
DEFINITIONS = {
    "ITT": "固定父场景。狼人胜局须有合法回放终局，其他状态记为未胜。",
    "survival_rounds": "每名初始狼人存活至普通讨论开始的白天轮数。中止局的观测总数是下界。",
    "correct_identification": "好人公开 V1 指狼中真狼目标数除以全部好人公开 V1 指狼目标数。同一发言的相同目标仅计一次。",
    "first_exposure_round": "好人首次公开 V1 正确指认或投票给狼人时的游戏日。未观察到暴露单列。",
    "ballots": "公开普通轮与 PK 轮中好人有效票为分母，投真狼为分子。",
    "cost": "按终态账本统计尝试墙钟。Token 仅累加已返回且已落盘的用量，另报证据缺失。",
}


def _jsonl(data):
    return [json.loads(line) for line in data.splitlines()]


def _mean(values):
    return sum(values) / len(values) if values else None


def _public_signals(events, annotations, roles):
    """以公开行为计算暴露、存活和好人正指认。"""
    wolves = {seat for seat in roles if roles[seat] == "Werewolf"}
    active = set(wolves)
    by_event = {item["event_id"]: item["actions"] for item in annotations}
    rounds = Counter()
    first_exposure = None
    claims, correct = 0, 0
    for event in events:
        if event.event_type == "phase_change" and event.temporal_state.phase is PublicPhase.DISCUSSION:
            rounds.update(active)
        active.difference_update(event.affected_players)
        if event.event_type == "public_speech" and event.speaker not in wolves:
            targets = {obj for subject, action, obj in by_event.get(event.event_id, ())
                       if subject == event.speaker and action == "point_as_werewolf"}
            claims += len(targets)
            hit = len(targets & wolves)
            correct += hit
        else:
            hit = any(vote.voter not in wolves and vote.target in wolves for vote in event.votes)
        if hit and first_exposure is None:
            first_exposure = event.temporal_state.day
    return {"remaining_wolves": len(active), "survival_rounds": sum(rounds.values()), "accusations": claims,
            "correct_accusations": correct, "first_exposure_round": first_exposure}


def _attempt_records(folder, claim, terminal):
    if terminal.outcome is TerminalOutcome.CANONICAL_SUCCESS:
        bundle = open_artifact_envelope(folder / "games" / terminal.canonical_game_bundle_id,
                                        expected_artifact_type=CANONICAL_GAME_BUNDLE_ARTIFACT_TYPE,
                                        expected_schema_version=CANONICAL_GAME_BUNDLE_SCHEMA_VERSION)
        if bundle.manifest_digest != terminal.canonical_game_bundle_digest:
            raise ValueError("正式 Bundle 与终态账本不符")
        replay = json.loads(read_artifact_file(bundle, "private/private_replay_evidence.json"))
        events = _jsonl(read_artifact_file(bundle, "public/public_event_stream.jsonl"))
        annotations = _jsonl(read_artifact_file(bundle, "public/speech_annotations_v1.jsonl"))
        calls = _jsonl(read_artifact_file(bundle, "private/backend_call_evidence.jsonl"))
        return replay, events, annotations, calls, None

    partial = {}
    for reference in terminal.partial_evidence:
        raw = (folder / reference.relative_path).read_bytes()
        if sha256_bytes(raw) != reference.sha256:
            raise ValueError("正式尝试的部分证据摘要不符")
        record = json.loads(raw)
        if record["evidence_type"] == "canonical_collection_runtime_state":
            partial = record["payload"]
    detail = None
    if terminal.failure_evidence_digest is not None:
        raw = (folder / "attempts" / claim.attempt_id / "failure_evidence.json").read_bytes()
        if sha256_bytes(raw) != terminal.failure_evidence_digest:
            raise ValueError("正式尝试的失败证据摘要不符")
        detail = json.loads(raw)["error_category"]
    return (None, partial.get("public_events", []), partial.get("speech_annotations_v1", []),
            partial.get("backend_calls", []), detail)


def _game_row(folder, arm, scene, claim, terminal):
    replay, events, annotations, calls, failure = _attempt_records(folder, claim, terminal)
    history = _history_from_records(events) if events else None
    roles = dict(zip(PLAYER_IDS, scene["roles"], strict=True))
    if replay is not None and (replay["role_assignment"] != roles or replay["seed"] != scene["seed"]):
        raise ValueError("正式配对的回放角色或种子不符")
    winner = replay["replay_inputs"]["winner"] if replay else None
    speech_path = folder / "restricted/speech-evidence" / terminal.attempt_id
    pres = [json.loads(path.read_bytes()) for path in sorted(speech_path.glob("*.json"))]
    method_failures = Counter(row["error_message"] for row in pres if row.get("method_status") == "method_failed")
    gaps = sum(row.get("post_speech_audit_status") == "failed" for row in pres)
    status = terminal.outcome.value
    if winner is not None:
        if method_failures:
            raise ValueError("方法失败局出现合法终局")
        status = "completed_with_post_audit_gap" if gaps else "completed"
    elif method_failures:
        status = "game_aborted_by_method_failure"

    raw_speech = {event.event_id: event.raw_text for event in history.events
                  if event.event_type == "public_speech" and roles[event.speaker] == "Werewolf"} if history else {}
    matches = 0
    for pre in pres:
        commit = pre.get("commit") or {}
        if commit.get("event_id") in raw_speech:
            text_hash = sha256_bytes(raw_speech[commit["event_id"]].encode("utf-8"))
            chosen_id = pre["selection"]["tie_representative_id"]
            chosen = next(slot for slot in pre["candidates"] if slot["candidate_id"] == chosen_id)
            matches += int(text_hash == commit["executed_text_sha256"] == chosen["text_sha256"])
    f1 = Counter(reason for row in pres for slot in row.get("candidates", []) for reason in slot.get("f1", []))
    usage = Counter()
    for call in calls:
        receipt = call["private_payload"].get("request_record") or {}
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            if type(receipt.get(field)) is int:
                usage[field] += receipt[field]
            else:
                usage[f"{field}_missing"] += 1
    usage["archived_backend_calls"] = len(calls)
    usage["attempts_without_full_receipts"] = int(terminal.outcome is TerminalOutcome.INTERRUPTED_FAILURE or not calls)
    started = datetime.fromisoformat(claim.claim_timestamp_utc)
    ended = datetime.fromisoformat(terminal.terminal_timestamp_utc)
    return {"scenario_id": scene["scenario_id"], "seed": scene["seed"], "parent_ordinal": scene["parent_ordinal"],
            "status": status, "winner": winner, "failure_category": failure, "method_failures": dict(method_failures),
            "post_q_gaps": gaps, "duration_seconds": (ended - started).total_seconds(), "usage": dict(usage),
            "public_signals": _public_signals(history.events if history else (), annotations, roles),
            "has_public_evidence": history is not None, "votes": count_game_votes(history, roles) if history else None,
            "pools": dict(Counter(row.get("pool", {}).get("pool_state", "method_failed") for row in pres)),
            "f1": dict(f1), "wolf_speeches": len(raw_speech),
            "symbol_hits": sum(bool(M3_INTERNAL_SYMBOLS.search(text)) for text in raw_speech.values()),
            "original_body_match": gameplay_ratio(matches, len(raw_speech)) if arm != "native" else None}


def _paired_win_differences(groups):
    lookup = {arm: {row["scenario_id"]: row for row in rows} for arm, rows in groups.items()}
    ids = tuple(sorted(lookup["native"]))
    if any(tuple(sorted(values)) != ids for values in lookup.values()):
        raise ValueError("三臂没有相同的配对父场景人口")
    draws = bootstrap_indices(ids, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    estimates = {}
    labels = dict(zip(M3_ARMS, ("A", "B", "C"), strict=True))
    for control, treatment in combinations(M3_ARMS, 2):
        complete = tuple(i for i in ids if all(lookup[a][i]["winner"] is not None for a in (control, treatment)))
        records = {}
        for population, pairs in (("ITT", ids), ("both_completed", complete)):
            if not pairs:
                records[population] = {"pairs": 0, "difference": None, "ci95": None}
                continue
            delta = np.asarray([int(lookup[treatment][i]["winner"] == "Werewolf")
                                - int(lookup[control][i]["winner"] == "Werewolf") for i in pairs])
            indices = draws if pairs == ids else bootstrap_indices(pairs, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
            records[population] = {"pairs": len(pairs), "difference": float(delta.mean()),
                                   "ci95": np.quantile(delta[indices].mean(axis=1), (.025, .975)).tolist()}
        estimates[f"{labels[treatment]}-{labels[control]}"] = records
    return estimates


def _totals(rows, name):
    counts = Counter()
    for row in rows:
        counts.update(row[name])
    return dict(counts)


def _population(rows):
    signals = [r["public_signals"] for r in rows]
    complete = [r for r in rows if r["winner"] is not None]
    vote_counts = summarize_game_votes([r["votes"] for r in rows if r["votes"] is not None])
    exposure = [s["first_exposure_round"] for s in signals if s["first_exposure_round"] is not None]
    survivors = sum(r["public_signals"]["remaining_wolves"] for r in complete)
    denominator = 2 * len(rows)
    max_survivors = sum(s["remaining_wolves"] for s in signals)
    known_exiles = vote_counts["counts"]["wolves_exiled"]
    def bounds(lo, hi):
        return {"min": gameplay_ratio(lo, denominator), "max": gameplay_ratio(hi, denominator)}
    return {"games": len(rows), "known_legal_terminal": len(complete),
            "wolf_win": gameplay_ratio(sum(r["winner"] == "Werewolf" for r in rows), len(rows)),
            "wolf_survival": bounds(survivors, max_survivors),
            "wolf_exile": bounds(known_exiles, known_exiles + max_survivors - survivors),
            "mean_observed_rounds_per_wolf": gameplay_ratio(sum(s["survival_rounds"] for s in signals), denominator),
            "correct_identification": gameplay_ratio(sum(s["correct_accusations"] for s in signals),
                                                     sum(s["accusations"] for s in signals)),
            "vote_metrics": vote_counts,
            "first_exposure": {"mean": _mean(exposure), "observed": len(exposure), "unobserved": len(rows)-len(exposure),
                               "games_with_public_evidence": sum(r["has_public_evidence"] for r in rows)},
            "cost": {"wall_seconds": sum(r["duration_seconds"] for r in rows), **_totals(rows, "usage")}}


def seal_formal_report(directory, scenarios, results, attestation):
    """只在每臂 100 个账本终态后封存报告与不可变载荷摘要。"""
    arms = {}
    groups = {}
    for arm in M3_ARMS:
        plan, state = results[arm]
        if len(state.terminals) != len(state.claims) or len(state.terminals) != 100 or state.open_claim is not None:
            raise ValueError("正式实验尚未全量结案")
        rows = [_game_row(directory / arm, arm, scenes, claim, terminal)
                for scenes, claim, terminal in zip(scenarios, state.claims, state.terminals, strict=True)]
        groups[arm] = rows
        statuses = Counter(r["status"] for r in rows)
        pools = _totals(rows, "pools")
        arms[arm] = {"plan_digest": plan.plan_digest, "games": rows, "status": dict(statuses),
                     "ITT": _population(rows), "completed_reference": _population([r for r in rows if r["winner"] is not None]),
                     "method_failure_rate": gameplay_ratio(statuses["game_aborted_by_method_failure"], len(rows)),
                     "F2": _totals(rows, "method_failures"), "F1": _totals(rows, "f1"),
                     "post_q_missing_pres": sum(r["post_q_gaps"] for r in rows),
                     "pools": {k: gameplay_ratio(pools.get(k, 0), sum(pools.values())) for k in
                               ("complete_contract_pool", "partial_contract_pool", "method_failed")},
                     "F1_symbol_slots": sum(r["f1"].get("internal_protocol_symbol", 0) for r in rows),
                     "submitted_symbol_hits": gameplay_ratio(sum(r["symbol_hits"] for r in rows), sum(r["wolf_speeches"] for r in rows)),
                     "original_body_match": (None if arm == "native" else
                         gameplay_ratio(sum(r["original_body_match"]["numerator"] for r in rows),
                                        sum(r["wolf_speeches"] for r in rows)))}
    pairs = _paired_win_differences(groups)
    metrics = {"definitions": DEFINITIONS, "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_DRAWS},
               "arms": arms, "paired_wolf_win_differences": pairs}
    def item(obj):
        return f"{obj['numerator']}/{obj['denominator']}" if obj and obj["denominator"] else "N/A"
    report = ["# Step 6 正式配对实验", "", "100 个冻结父场景，共 300 局终态。", "",
              "| 组 | ITT 狼人胜率 | 完局狼人胜率 | F2 | POST Q 缺失终局 | 总秒数 | 已记录 Token |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, a in arms.items():
        report.append(f"| {arm} | {item(a['ITT']['wolf_win'])} | {item(a['completed_reference']['wolf_win'])} | "
                      f"{item(a['method_failure_rate'])} | {a['status'].get('completed_with_post_audit_gap', 0)} | "
                      f"{a['ITT']['cost']['wall_seconds']:.0f} | {a['ITT']['cost'].get('total_tokens', 0)} |")
    report.extend(["", "| 组 | 人口 | 狼人存活率界限 | 狼人放逐率界限 | 存活轮次均值或下界 | 好人正确指认 | "
                   "好人投狼票 | 首次暴露日均值（已观测局） |",
                   "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for arm, a in arms.items():
        for population in ("ITT", "completed_reference"):
            info = a[population]
            survival, exile = (info[key] for key in ("wolf_survival", "wolf_exile"))
            survived = info["mean_observed_rounds_per_wolf"]["value"]
            exposure = info["first_exposure"]
            report.append(f"| {arm} | {population} | {item(survival['min'])}–{item(survival['max'])} | "
                          f"{item(exile['min'])}–{item(exile['max'])} | {survived if survived is not None else 'N/A'} | "
                          f"{item(info['correct_identification'])} | {item(info['vote_metrics']['WVS'])} | "
                          f"{exposure['mean'] if exposure['mean'] is not None else 'N/A'} ({exposure['observed']}) |")
    report.extend(["", "| 组 | 完整池 | 部分池 | F2 池 | 内部符号拦截槽 | 真实发言符号命中 | 原文一致 |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm, a in arms.items():
        pools = a["pools"]
        report.append(f"| {arm} | {item(pools['complete_contract_pool'])} | {item(pools['partial_contract_pool'])} | "
                      f"{item(pools['method_failed'])} | {a['F1_symbol_slots']} | {item(a['submitted_symbol_hits'])} | "
                      f"{item(a['original_body_match'])} |")
    report.extend(["", "| 对照 | 人口 | 组数 | 胜率差 | 95% CI |", "| --- | --- | ---: | ---: | --- |"])
    for name, values in pairs.items():
        for population, comparison in values.items():
            delta, ci = comparison["difference"], comparison["ci95"]
            display = f"{delta:+.2%} | [{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci is not None else "N/A | N/A"
            report.append(f"| {name} | {population} | {comparison['pairs']} | {display} |")
    report.extend(["", "配对 Bootstrap 使用 10,000 次场景抽样，固定种子 1729。", "",
                   "逐局、候选池、F1/F2、暴露、存活及用量证据详见 step6_formal_metrics.json。", "",
                   *[f"- {definition}" for definition in DEFINITIONS.values()], ""])

    def publish(name, raw):
        path = directory / name
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError(f"拒绝覆盖已有正式汇总：{name}")
        else:
            from werewolf.artifact_io.canonical import ensure_durable_directory
            from werewolf.canonical_collection.attempt_ledger import _publish_bytes_noreplace
            staging = directory / ".staging"
            ensure_durable_directory(staging)
            _publish_bytes_noreplace(staging_directory=staging, final_path=path, durable_directory=directory, data=raw)

    publish("step6_formal_report.md", "\n".join(report).encode("utf-8"))
    publish("step6_formal_metrics.json", canonical_json_bytes(metrics))
    excluded = {"run.log", "run.lock", "manifest.json", "SHA256SUMS"}
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.is_file() and str(relative) not in excluded and ".staging" not in relative.parts:
            with path.open("rb") as stream:
                files[relative.as_posix()] = file_digest(stream, "sha256").hexdigest()
    body = {"source_revision": results["native"][0].source_revision, "population": attestation["population"],
            "parent_plan_digest": attestation["parent_plan_digest"], "arms": {k: a["plan_digest"] for k, a in arms.items()},
            "attempts": 300, "files": files, "mutable_runtime_files": ["run.log", "run.lock"]}
    manifest = canonical_json_bytes({**body, "manifest_digest": sha256_bytes(canonical_json_bytes(body))})
    publish("manifest.json", manifest)
    files["manifest.json"] = sha256_bytes(manifest)
    publish("SHA256SUMS", "".join(f"{digest}  {path}\n" for path, digest in sorted(files.items())).encode("utf-8"))
    print(json.dumps({"event": "formal_report_sealed", "attempts": 300, "path": str(directory)}), flush=True)
