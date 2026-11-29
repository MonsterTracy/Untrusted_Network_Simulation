"""在既有固定 PRE 用生产任务构造器比较两臂，无语言模型调用。"""

from collections import Counter, defaultdict
import json
from itertools import chain

from scripts import analyze_observer_dtrs_speech_candidates as candidates
from scripts import evaluate_observer_dtrs_speech_consequences as replay
from scripts import fit_observer_dtrs_report_state as e1
from werewolf.agents.prompt_template_v0 import discussion_actions_for_speaker
from werewolf.artifact_io import open_artifact_envelope, read_artifact_file
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.observer_dtrs import matrix_planner as matrix, report_state_probability as probability
from werewolf.observer_dtrs.context import contexts_for_pre


def archived_panels(teammate, e1_path, selected, inputs):
    """精确联结只含预测字段的封存记录，不用报告结果筛选观察者。"""
    e1_archive = open_artifact_envelope(e1_path, expected_artifact_type=probability.ARTIFACT_TYPE,
                                        expected_schema_version=probability.ARTIFACT_TYPE)
    if e1_archive.manifest_digest != e1.E1_MANIFEST_DIGEST:
        raise ValueError("矩阵机制诊断需要封存 E1 折外产物")
    panels = defaultdict(dict)
    for archive, double in ((teammate, True), (e1_archive, False)):
        for line in read_artifact_file(archive, "oof_predictions.jsonl").splitlines():
            row = json.loads(line)
            key = candidates.pre_key(row)
            entry = selected.get(key)
            if entry is None or (entry["alive_wolves"] == 2) != double:
                continue
            pre, team, _ = inputs[key]
            alive = tuple(seat for seat in pre.alive_observer_ids if seat in team)
            if (any(row.get(field) != entry[field] for field in ("fold", "attempt_id", "step_index", "prefix_digest"))
                    or row["acting_wolf"] != pre.current_speaker or tuple(row["alive_wolf_ids"]) != alive):
                raise ValueError(f"折外记录的 PRE 来源不符：{key}")
            seat = row["observer_id"]
            if seat not in pre.alive_observer_ids or seat in team or seat in panels[key]:
                raise ValueError(f"折外记录的观察者无效或重复：{key} {seat}")
            if double:
                head = row["methods"]["tom_conditioned"]
                panels[key][seat] = {**row["e1"], "pm": head["pm"],
                                     "joint": tuple(head[state] for state in ("E00", "E01", "E10", "E11"))}
            else:
                panels[key][seat] = {field: row[field] for field in ("ps", "pT")}
    return panels


def _action_records(actions):
    return [[act.action, act.target] for act in sorted(actions, key=lambda act: (act.action, act.target or 0))]


def prepare(pre, team):
    """离线从权威边界恢复原生动作快照及完整合法观察者。"""
    order, _, observers, _ = candidates.speech_window(pre, team)
    alive = contexts_for_pre(pre, team)[0].alive_wolf_ids
    actor = PLAYER_IDS.index(pre.current_speaker) + 1
    targets = [i for i, seat in enumerate(PLAYER_IDS, 1) if seat in order and i != actor]
    snapshot = discussion_actions_for_speaker(actor, targets)
    return alive, observers, snapshot, matrix.build_tasks(pre, alive, observers, snapshot)


def compare(pre, team, panel, *, prepared=None):
    alive, observers, snapshot, table = prepare(pre, team) if prepared is None else prepared
    if set(panel) != set(observers):
        return {"status": "unavailable", "reason": "incomplete_oof_observer_panel",
                "observers": observers, "missing_observers": sorted(set(observers) - set(panel))}
    public = tuple(i for i, t in enumerate(table) if t.required_premise is None)
    output, permissions, masks, task_ids, unions = {}, {}, {}, {}, {}
    for arm in matrix.ARMS:
        permissions[arm] = matrix.permissions(panel, double=len(alive) == 2, arm=arm)
        active = matrix.active_tasks(table, permissions[arm])
        task_ids[arm] = set(chain.from_iterable(active.values()))
        masks[arm] = matrix.main_actions(active, snapshot)
        unions[arm] = set().union(*masks[arm].values())
        duplicate = Counter(chain.from_iterable(masks[arm].values()))
        output[arm] = {
            "activated": list(active), "budget": len(active), "prediction_tasks": len(task_ids[arm]) - len(public),
            "task_indices_by_cell": {cell: list(tasks) for cell, tasks in active.items()},
            "permitted": sorted(permissions[arm]),
            "main_actions": {cell: _action_records(acts) for cell, acts in masks[arm].items()},
            "global_main_actions": _action_records(unions[arm]),
            "repeated_main_actions": _action_records(act for act, count in duplicate.items() if count > 1),
        }
    first, second = matrix.ARMS
    changed_cells = [cell for cell in matrix.CELLS if masks[first].get(cell) != masks[second].get(cell)]
    # 缺席格的空集与激活格分别记录，便于分辨显式失活和同格动作变化。
    within = [cell for cell in changed_cells if cell in masks[first] and cell in masks[second]]
    both_public = all(task_ids[arm].intersection(public) == set(public) for arm in matrix.ARMS)
    if not (both_public and permissions[first] <= permissions[second] and task_ids[first] <= task_ids[second]
            and all(acts <= masks[second].get(cell, frozenset()) for cell, acts in masks[first].items())):
        raise ValueError("同一 PRE 的三支许可或任务不包含于 MAP 对照")
    missing_from_3wd = task_ids[second] - task_ids[first]
    return {
        "status": "ok", "observers": observers, "task_table": matrix.task_records(matrix.active_tasks(
            table, {t.required_premise for t in table})), "common_task_count": len(table), "public_tasks": len(public),
        "snapshot": _indexed_snapshot(snapshot), "arms": output,
        "all_bnd": not permissions[first],
        "public_supported_when_all_bnd": bool(masks[first]) if not permissions[first] else None,
        "difference": {
            "map_only_task_indices": sorted(missing_from_3wd),
            "map_only_activated": [cell for cell in masks[second] if cell not in masks[first]],
            "within_cell": within,
            "map_only_main_actions_by_cell": {
                cell: _action_records(masks[second][cell] - masks[first].get(cell, frozenset()))
                for cell in changed_cells},
            "map_only_global_main_actions": _action_records(unions[second] - unions[first]),
            "task_basis_only": bool(missing_from_3wd) and not changed_cells,
        },
    }


def _indexed_snapshot(snapshot):
    from werewolf.agents.prompt_template_v0 import project_discussion_vote_stances

    return {
        "content_snapshot": [[act.action, act.target] for act in snapshot],
        "vote_stances": [None if isinstance(act, str) else [act.action, act.target]
                         for act in project_discussion_vote_stances(snapshot)],
    }


def summarize(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    n = len(valid)
    all_bnd = [row for row in valid if row["all_bnd"]]

    def proportion(count):
        return count / n if n else None

    arms = {}
    for arm in matrix.ARMS:
        reports = [row["arms"][arm] for row in valid]
        counts = Counter(cell for report in reports for cell in report["activated"])
        budgets = Counter(report["budget"] for report in reports)
        arms[arm] = {"activation_counts": {cell: counts[cell] for cell in matrix.CELLS},
                     "activation_frequencies": {cell: proportion(counts[cell]) for cell in matrix.CELLS},
                     "budget_distribution": {str(size): count for size, count in sorted(budgets.items())},
                     "single_candidate_fraction": proportion(budgets[1]),
                     "multiple_candidate_fraction": proportion(sum(v for k, v in budgets.items() if k > 1)),
                     "duplicate_action_pres": sum(bool(report["repeated_main_actions"]) for report in reports)}
    diff = {key: sum(bool(row["difference"][key]) for row in valid) for key in (
        "map_only_task_indices", "map_only_activated", "within_cell", "map_only_global_main_actions", "task_basis_only")}
    return {"planned_pres": len(rows), "status_counts": dict(Counter(row["status"] for row in rows)),
            "arm_summaries": arms, "paired_difference_counts": diff,
            "task_basis_only_fraction": proportion(diff["task_basis_only"]), "all_bnd_pres": len(all_bnd),
            "all_bnd_with_public_support": sum(row["public_supported_when_all_bnd"] for row in all_bnd)}


def evaluate(plan, publication, teammate, e1_path):
    inputs = replay.load_candidate_inputs(plan, publication)
    selected = {candidates.pre_key(row): row for row in plan["selected"]}
    panels = archived_panels(teammate, e1_path, selected, inputs)
    rows = []
    for key, entry in selected.items():
        pre, team, _ = inputs[key]
        try:
            result = compare(pre, team, panels.get(key, {}))
        except (ValueError, TypeError, KeyError) as error:
            result = {"status": "failed", "reason": "task_construction_failed", "detail": str(error)}
        rows.append({**entry, **result})
    return summarize(rows), rows
