"""在封存四态预测上选择三对象共享阈值并诊断 Development 风险。"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from math import fsum, lcm
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from scripts import analyze_observer_dtrs_report_state_risk as e2
from scripts import fit_observer_dtrs_teammate as teammate
from werewolf.artifact_io import canonical_json_bytes, open_artifact_envelope, publish_artifact, read_artifact_file, sha256_bytes
from werewolf.observer_dtrs import report_state_decision as decision


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = e2.development.frozen.DATA / "dtrs/report-state-six-risk"
ARTIFACT_TYPE = "observer_dtrs_report_state_six_risk"
TEAMMATE_DIGEST = "bcd28a0c94009dc61fc87b5f44cb2638d1ddc47cfb8d849e8122728d50dfbd09"
EXPECTED = {
    "oof": {"games": 3726, "pres": 11405, "records": 47647},
    "fold4": {"games": 941, "pres": 2904, "records": 12082},
}
NEG, _, POS = teammate.REGIONS
SELECTION_FOLDS = (0, 1, 2, 3)
MASTER_SEED = 20261207
REPLICATES = 10_000
MIN_GAMES = 100
BUDGET = .10


class RiskPopulation:
    """仅以封存预测和原始命中标签构造局等权统计输入。"""

    def __init__(self, rows, wolf_count, stage):
        width = 1 if wolf_count == 1 else 3
        if stage not in (0, 1) or not rows:
            raise ValueError("风险人口为空或阶段无效")
        self.folds = SELECTION_FOLDS if stage == 0 else (4,)
        game_folds = {}
        row_keys = set()
        for game, pre, seat, fold, probabilities, labels in rows:
            if (fold not in self.folds or game_folds.setdefault(game, fold) != fold
                    or (game, pre, seat) in row_keys or len(probabilities) != width or len(labels) != width
                    or not all(type(p) in (float, int) and 0 <= p <= 1 for p in probabilities)
                    or not all(type(y) is bool for y in labels)):
                raise ValueError("预测行的身份、折或列不符合风险人口")
            row_keys.add((game, pre, seat))
        self.wolf_count = wolf_count
        self.games = tuple(sorted(game_folds, key=str.encode))
        self.game_folds = tuple(game_folds[g] for g in self.games)
        lookup = {g: i for i, g in enumerate(self.games)}
        self.game_index = np.asarray([lookup[row[0]] for row in rows])
        self.pres = tuple((row[0], row[1]) for row in rows)
        self.population = {"games": len(self.games), "pres": len(set(self.pres)), "rows": len(rows)}
        self.probabilities = np.asarray([row[4] for row in rows], dtype=np.float64)
        self.truth = np.asarray([row[5] for row in rows], dtype=bool)
        self.sizes = np.bincount(self.game_index)
        self.scale = lcm(*map(int, self.sizes))
        if len(self.games) * self.scale > 2**53:
            raise ValueError("局等权整数乘积超出 binary64 的精确整数范围")
        self.units = np.asarray([self.scale // int(n) for n in self.sizes], dtype=np.int64)
        self.total = self.scale * len(self.games)
        self.weights = np.zeros((REPLICATES, len(self.games)), dtype="<u4")
        for fold in self.folds:
            indices = np.flatnonzero(np.asarray(self.game_folds) == fold)
            n = len(indices)
            if not n:
                continue
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                [MASTER_SEED, stage, wolf_count, fold])))
            draws = rng.integers(0, n, size=(REPLICATES, n), dtype=np.int64)
            for i, draw in enumerate(draws):
                self.weights[i, indices] = np.bincount(draw, minlength=n)
        self.weights_float = self.weights.astype(np.float64)
        binding = {"shape": list(self.weights.shape), "dtype": "<u4", "order": "C",
                   "byte_order": "little", "game_ids": self.games, "game_folds": self.game_folds,
                   "stage_id": stage, "pop_id": wolf_count}
        self.binding = {**binding, "games_sha256": sha256_bytes(canonical_json_bytes(self.games)),
                        "weights_bytes_sha256": sha256_bytes(self.weights.tobytes()),
                        "bound_sha256": sha256_bytes(canonical_json_bytes(binding) + self.weights.tobytes())}
        self.verified = 0

    def mask(self, column, direction, cut):
        p = self.probabilities[:, column]
        return p <= cut if direction == NEG else p >= cut

    def counts(self, column, direction, cut):
        selected = self.mask(column, direction, cut)
        errors = selected & (self.truth[:, column] == (direction == NEG))
        return (np.bincount(self.game_index[selected], minlength=len(self.games)),
                np.bincount(self.game_index[errors], minlength=len(self.games)))

    def risk_reference(self, a, b, draw):
        """按固定游戏顺序对每个局贡献执行权威 binary64 求和。"""
        n = fsum(float(w) * float(x) for w, x in zip(draw, b, strict=True) if w and x)
        d = fsum(float(w) * float(x) for w, x in zip(draw, a, strict=True) if w and x)
        return n / d if d else None

    def _bootstrap(self, counts, stat_orders=(249, 7999, 9499, 9749), *, joint=False):
        # 统一整数分母后的非负点积在 2**53 范围内精确。
        a_counts = np.column_stack([a for a, _ in counts])
        b_counts = np.column_stack([b for _, b in counts])
        ag = a_counts / self.sizes[:, None]
        bg = b_counts / self.sizes[:, None]
        mass = self.weights_float @ (a_counts * self.units[:, None]).astype(np.float64)
        errs = self.weights_float @ (b_counts * self.units[:, None]).astype(np.float64)
        zero = mass == 0
        risks = np.divide(errs, mass, out=np.ones_like(mass), where=~zero)
        # 每项二进制除法、一次乘法、fsum 和最终比率的舍入误差合计小于此界。
        # 此界只定位需要用 fsum 重算的抽样值，预算和同分比较始终精确。
        bound = 16 * np.finfo(np.float64).eps
        outputs = []
        for col, rs in enumerate(risks.T):
            order = []
            exact = {}

            def authoritative(i):
                if i not in exact:
                    exact[i] = (1.0 if zero[i, col] else 0.0 if errs[i, col] == 0
                                else 1.0 if errs[i, col] == mass[i, col] else self.risk_reference(
                                    ag[:, col], bg[:, col], self.weights[i]))
                    if abs(exact[i] - rs[i]) > bound:
                        raise ArithmeticError("整数向量化与 fsum 误差界不成立")
                return exact[i]

            for k in stat_orders:
                low_endpoint = k == 249
                values = np.where(zero[:, col], 0., rs) if low_endpoint else rs
                pivot = np.partition(values, k)[k]
                lo, hi = pivot - 2 * bound, pivot + 2 * bound
                nearby = np.flatnonzero((lo <= values) & (values <= hi))
                position = k - int(np.count_nonzero(values < lo))
                candidates = sorted(0. if low_endpoint and zero[i, col] else authoritative(i) for i in nearby)
                order.append(candidates[position])
            if joint:
                for i in np.flatnonzero(abs(rs - BUDGET) <= bound):
                    rs[i] = authoritative(i)
            self.verified += 1
            outputs.append(dict(u80=order[1], u95=order[2], ci95=[order[0], order[3]],
                                zero_support_replicates=int(zero[:, col].sum()),
                                zero_support_fraction=float(zero[:, col].mean())))
        return outputs, float(np.all(risks <= BUDGET, axis=1).mean()) if joint else None

    def direction_report(self, column, direction, cut, bootstrap=None):
        a, b = self.counts(column, direction, cut)
        masses, errors = a / self.sizes, b / self.sizes
        fold_reports = []
        for fold in self.folds:
            flag = np.asarray(self.game_folds) == fold
            admitted = fsum(masses[flag])
            fold_reports.append({"fold": fold, "support_games": int(np.count_nonzero(a[flag])),
                                 "rows": int(a[flag].sum()), "error_rows": int(b[flag].sum()),
                                 "coverage": admitted / int(flag.sum()) if flag.any() else 0.,
                                 "risk": fsum(errors[flag]) / admitted if admitted else None})
        mass, error = fsum(masses), fsum(errors)
        exact = int(b @ self.units), int(a @ self.units)
        mask = self.mask(column, direction, cut)
        stability = bootstrap or self._bootstrap([(a, b)])[0][0]
        return {"support_games": int(np.count_nonzero(a)), "support_pres": len(
                    {pre for pre, included in zip(self.pres, mask, strict=True) if included}),
                "rows": int(a.sum()), "error_rows": int(b.sum()), "coverage": mass / len(self.games),
                "risk": error / mass if mass else None, "exact_risk": str(Fraction(*exact)) if exact[1] else None,
                "folds": fold_reports, "zero_support_fold_flag": any(not r["support_games"] for r in fold_reports),
                "stability_margin": BUDGET - max(error / mass, stability["u80"]) if mass else None,
                **stability}


def empirical_breakpoints(pop, direction, grid):
    """一次累计相同概率块，取得每个共享断点的精确权重与支持局。"""
    results = []
    for p, y in zip(pop.probabilities.T, pop.truth.T, strict=True):
        sign = 1 if direction == NEG else -1
        score = p * sign
        order = np.argsort(score, kind="stable")
        rank = np.searchsorted(score[order], grid * sign, side="right")
        units = pop.units[pop.game_index[order]]
        mass = np.r_[0, np.cumsum(units, dtype=np.int64)][rank]
        error = np.r_[0, np.cumsum(units * (y[order] == (direction == NEG)), dtype=np.int64)][rank]
        first = np.full(len(pop.games), np.inf)
        np.minimum.at(first, pop.game_index, score)
        support = np.searchsorted(np.sort(first), grid * sign, side="right")
        results.append((mass, error, support))
    return tuple(np.column_stack(values) for values in zip(*results, strict=True))


def direction_search(pop, direction, grid):
    mass, errors, support = empirical_breakpoints(pop, direction, grid)
    enough = support >= MIN_GAMES
    budget = (mass != 0) & (10 * errors <= mass)
    prescreen = (enough & budget).all(axis=1)
    candidates = []
    columns = tuple(range(pop.probabilities.shape[1]))
    stability = []
    for batch in np.array_split(np.flatnonzero(prescreen), max(1, (int(prescreen.sum()) + 23) // 24)):
        if not len(batch):
            continue
        # 同一个方向的多个切点共用矩阵乘法，随后逐列验证权威分位。
        counts = [pop.counts(c, direction, float(grid[i])) for i in batch for c in columns]
        stats, _ = pop._bootstrap(counts)
        for j, i in enumerate(batch):
            offset = j * len(columns)
            checked = []
            for c, (a, b) in enumerate(counts[offset:offset + len(columns)]):
                if (int(a @ pop.units), int(b @ pop.units), int(np.count_nonzero(a))) != (
                        mass[i, c], errors[i, c], support[i, c]):
                    raise ArithmeticError("向量累计与独立逐行端点统计不一致")
                r = fsum(b / pop.sizes) / fsum(a / pop.sizes)
                checked.append(max(r, stats[offset + c]["u80"]))
            stability.append((max(checked), float(grid[i]), int(i)))
            if max(checked) <= BUDGET:
                candidates.append((float(grid[i]), sum(map(int, mass[i])), max(checked)))
    ratio = np.divide(errors, mass, out=np.ones(mass.shape), where=mass != 0)
    near_index = (min(stability)[2] if stability else min(range(len(grid)), key=lambda i: (
        max(0, MIN_GAMES - int(support[i].min())), float(ratio[i].max()), -sum(map(int, mass[i])), i)))
    near = float(grid[near_index])
    return candidates, {
        "breakpoints": len(grid), "supported_per_event": (mass > 0).sum(axis=0).tolist(),
        "minimum_games_per_event": enough.sum(axis=0).tolist(),
        "empirical_admissible_per_event": (enough & budget).sum(axis=0).tolist(),
        "shared_minimum_games": int(enough.all(axis=1).sum()),
        "shared_empirical_admissible": int(prescreen.sum()), "shared_stable_admissible": len(candidates),
        "diagnostic_reference": {"threshold": near, "threshold_hex": near.hex(),
                                 "events": [pop.direction_report(c, direction, near) for c in columns]},
    }


def pair_points(wolf_count, negatives, positives):
    best = None
    pair_count = 0
    for beta, neg_mass, neg_risk in negatives:
        for alpha, pos_mass, pos_risk in positives:
            if (2 * beta if wolf_count == 2 else beta) >= alpha:
                continue
            pair_count += 1
            order = (-(neg_mass + pos_mass), -(BUDGET - max(neg_risk, pos_risk)), beta, -alpha)
            if best is None or order < best:
                best = order
    if best is not None:
        return decision.RiskPoint(wolf_count, best[2], -best[3]), pair_count
    if wolf_count == 1 and not negatives and positives:
        alpha, _, _ = min(positives, key=lambda x: (-x[1], -(BUDGET - x[2]), -x[0]))
        return decision.RiskPoint(1, None, alpha, neg_enabled=False), pair_count
    return None, pair_count


def evaluate_point(pop, point):
    columns = range(pop.probabilities.shape[1])
    active = [(d, c, point.beta if d == NEG else point.alpha)
              for d in (NEG, POS) if d != NEG or point.neg_enabled for c in columns]
    counts = [pop.counts(c, d, cut) for d, c, cut in active]
    stats, joint = pop._bootstrap(counts, joint=point.wolf_count == 2)
    events = {NEG: [], POS: []}
    for (direction, column, cut), stat in zip(active, stats, strict=True):
        events[direction].append(pop.direction_report(column, direction, cut, stat))
    regions = np.asarray([[point.region(float(p)) for p in row] for row in pop.probabilities])
    union, order = decision.label_conflicts(regions) if point.wolf_count == 2 else ((), ())
    bnd = [fsum(np.bincount(pop.game_index[col == decision.BND], minlength=len(pop.games)) / pop.sizes)
           / len(pop.games) for col in regions.T]
    determinate = [1 - v for v in bnd]
    names = ["Self", "Mate", "Team"] if point.wolf_count == 2 else ["Self=Team"]
    return {"events": events, "event_order": names,
            "zero_support_directions": [[event, direction] for direction, items in events.items()
                                        for event, item in zip(names, items) if not item["support_games"]],
            "bnd_coverage": bnd, "determinate_coverage": determinate,
            "mean_determinate_coverage": fsum(determinate) / len(determinate),
            "joint_six_budget_pass_fraction": joint, "union_conflicts": int(sum(union)),
            "label_order_violations": int(sum(order))}


def select_point(pop):
    if pop.folds != SELECTION_FOLDS:
        raise ValueError("选择只能使用 Fold 0–3")
    grid = np.unique(np.r_[0., pop.probabilities.ravel(), 1.])
    neg, neg_report = direction_search(pop, NEG, grid)
    pos, pos_report = direction_search(pop, POS, grid)
    point, n = pair_points(pop.wolf_count, neg, pos)
    if not point:
        reason = ("NO_FEASIBLE_DUAL_RULE" if pop.wolf_count == 2 else
                  "NO_FEASIBLE_SINGLE_POS" if not pos else "NO_ORDERED_SINGLE_PAIR")
        return {"status": reason, "rule": None, "compatible_pairs": n, NEG: neg_report, POS: pos_report,
                "pair_boundary": {"smallest_feasible_beta": min((x[0] for x in neg), default=None),
                                  "largest_feasible_alpha": max((x[0] for x in pos), default=None)}}
    evaluation = evaluate_point(pop, point)
    if evaluation["union_conflicts"] or evaluation["label_order_violations"]:
        raise ValueError("正式点实际标签违反并集或单调约束")
    for r in (r for rows in evaluation["events"].values() for r in rows):
        if (r["risk"] is None or r["support_games"] < MIN_GAMES
                or Fraction(r["exact_risk"]) > Fraction(1, 10) or max(r["risk"], r["u80"]) > BUDGET):
            raise ArithmeticError("最终工作点未通过权威风险核验")
    neg_summary = evaluation["events"][NEG][0] if point.neg_enabled else None
    rule = {**point.to_record(), "beta_hex": None if point.beta is None else float(point.beta).hex(),
            "alpha_hex": float(point.alpha).hex(), "neg_risk": neg_summary["risk"] if neg_summary else None,
            "neg_support_games": neg_summary["support_games"] if neg_summary else 0,
            "neg_coverage": neg_summary["coverage"] if neg_summary else 0.}
    return {"status": "SELECTED", "rule": rule, "compatible_pairs": n, NEG: neg_report, POS: pos_report,
            "evaluation": evaluation}


def sealed_risk_input(root, stage):
    """只读联结指定阶段的封存边际与原始报告，可通过 stdout 传给本地统计。"""
    base = root / "archive/legacy-1500/mixed-lineage/dtrs"
    pin = {
        "publication": (root / "publications/paper-development-qwen35-9b-1500-v1",
                        "396ea0fa3f3f03dd1dfce8b25c0162ca489b992321d0c9e6f772eb2b0c4a2acd"),
        "e1": (base / "report-state-epoch35-probability",
               "dc9d777d0ec00aa546152eec6c21a004c2fd5b132148ddaa820238f91891871d"),
        "mate": (base / "report-state-epoch35-teammate",
                 "7ab7951ab7f25d869a20b4e6f6152b805197b07c150491a4daeb52fea9ea4c32"),
    }
    if stage == 1:
        pin["replay"] = (base / "speech-consequence-epoch35-replay",
                         "079842868ef6b4bd976de1a0ff2912c9428525e306c62374fd93d67e36579dc5")
    elif stage != 0:
        raise ValueError("风险资产阶段无效")

    def safe_read(path):
        if not path.is_relative_to(root) or path.resolve(strict=True) != path:
            raise ValueError(f"拒绝不在授权数据根内的路径：{path}")
        return path.read_bytes()

    manifests = {}
    for name, (path, expected) in pin.items():
        m = json.loads(safe_read(path / "manifest.json"))
        fields = {k: v for k, v in m.items() if k != "manifest_digest"}
        if sha256_bytes(canonical_json_bytes(fields)) != expected or m["manifest_digest"] != expected:
            raise ValueError(f"封存父资产身份不符：{path}")
        manifests[name] = m

    def payload(name, file):
        raw = safe_read(pin[name][0] / file)
        expected = manifests[name]["file_table"][file]
        if len(raw) != expected["byte_size"] or sha256_bytes(raw) != expected["sha256"]:
            raise ValueError(f"载荷 SHA-256 或长度不符：{name}/{file}")
        return raw

    def jsonl(name, file):
        return [json.loads(row) for row in payload(name, file).splitlines()]

    def identity(row):
        return row["game_id"], row["boundary_id"], row["observer_id"]

    e, m = manifests["e1"], manifests["mate"]
    fold_file = "public/development_fold_manifest.json"
    fold_manifest = json.loads(payload("publication", fold_file))
    fold_digest = fold_manifest["manifest_digest"]
    if (m["e1_manifest_digest"] != e["manifest_digest"]
            or any(e[k] != m[k] for k in ("capsule_digest", "q_manifest_digest", "publication_digest",
                                          "fold_manifest_digest"))
            or e["publication_digest"] != manifests["publication"]["manifest_digest"]
            or e["fold_manifest_digest"] != fold_digest):
        raise ValueError("冻结头及校准人口身份不一致")
    folds = set(SELECTION_FOLDS) if stage == 0 else {4}
    membership = {x["game_id"]: x["fold_index"] for x in fold_manifest["ranked_games"] if x["fold_index"] in folds}
    games_source = {x["game_id"]: x for x in manifests["publication"]["development_games"] if x["game_id"] in membership}
    streams = [("e1", "oof_predictions.jsonl"), ("mate", "oof_predictions.jsonl")] if stage == 0 else [
        ("replay", "records.jsonl"), ("mate", "fold4_predictions.jsonl")]
    left, right = (jsonl(name, file) for name, file in streams)
    if stage == 1:
        replay = manifests["replay"]
        if (replay["probability_source"]["probability_manifest_digest"] != e["manifest_digest"]
                or replay["teammate_manifest_digest"] != m["manifest_digest"]
                or replay["final_tom"]["capsule_digest"] != e["capsule_digest"]):
            raise ValueError("E3 父 PRE 既有 E1 概率与部署头身份不一致")
        # E1 档案只保存 OOF；单狼留出边际来自 E3 封存的真实父 PRE，使用已保存的 Carry。
        keys = ("game_id", "boundary_id", "prefix_digest", "attempt_id", "step_index", "acting_wolf", "alive_wolf_ids")
        if not all(x["status"] == "predicted" and x["input_verified"] for x in left):
            raise ValueError("E3 父 PRE 存在无法使用的记录")
        left = [{**{k: x[k] for k in keys}, "fold": 4, "observer_id": seat, **row}
                for x in left for seat, row in x["current_exposure"]["observers"].items()]
    mate = {identity(x): x for x in right}
    if len(mate) != len(right) or len(left) != len({identity(x) for x in left}):
        raise ValueError("封存概率的观察者身份重复")
    by_game = {}
    for row in left:
        by_game.setdefault(row["game_id"], []).append(row)
    if set(membership) != set(games_source) or set(membership) != set(by_game):
        raise ValueError("预测文件与指定阶段的游戏成员不一致")
    rows = {"single": [], "dual": []}
    for g, records in by_game.items():
        bundle = json.loads(payload("publication", f"public/games/{g}.json"))
        if bundle["game_id"] != g or bundle["bundle_digest"] != games_source[g]["bundle_digest"]:
            raise ValueError("标签游戏与 Publication 绑定不一致")
        pres = {p["boundary_id"]: p for p in bundle["authoritative_pre_prefixes"]}
        obs = {o["observation_id"]: o for o in bundle["belief_observations"]}
        # 用本阶段封存预测中的绝对狼席标识复核公开 PRE，避免读取跨折的角色侧表。
        roles = {wolf for row in records for wolf in row["alive_wolf_ids"]}
        expected = {(p["boundary_id"], seat) for p in pres.values() if p["current_speaker"] in roles
                    for seat in set(p["alive_observer_ids"]) - roles}
        if expected != {identity(x)[1:] for x in records}:
            raise ValueError(f"合法 PRE 与存活非狼观察者覆盖不完整：{g}")
        for item in records:
            _, b, observer = identity(item)
            p = pres[b]
            wolfs = set(p["alive_observer_ids"]) & roles
            actor = p["current_speaker"]
            link = next(x["observation_id"] for x in p["belief_observation_links"] if x["observer_id"] == observer)
            o = obs[link]
            if (item["fold"] != membership[g] or item["prefix_digest"] != p["prefix_digest"]
                    or item["step_index"] != p["step_index"] or set(item["alive_wolf_ids"]) != wolfs
                    or item["acting_wolf"] != actor or actor not in wolfs
                    or (o["observer_id"], o["attempt_id"], o["prefix_digest"], o["status"], o["label_observed"]) !=
                    (observer, item["attempt_id"], p["prefix_digest"], "success", True)):
                raise ValueError("概率与成功原始报告不能按 PRE 身份联结")
            support = set(o["suspicion_support"])
            ps, pt = item["ps"], item["pT"]
            if ps != item["q2"] or pt != item["q1"] + item["q2"]:
                raise ValueError("E1 边际不一致")
            if len(wolfs) == 1:
                if ps != pt or item["q1"] != 0:
                    raise ValueError("单狼结构零不成立")
                rows["single"].append((g, b, observer, membership[g], [ps], [actor in support]))
                continue
            if len(wolfs) != 2:
                raise ValueError("无效的存活狼人数量")
            simultaneous = mate.pop(identity(item))
            if (any(simultaneous[k] != item[k] for k in (
                    "fold", "attempt_id", "prefix_digest", "step_index", "acting_wolf", "alive_wolf_ids"))
                    or any(simultaneous["e1"][k] != item[k] for k in ("q0", "q1", "q2", "ps", "pT"))):
                raise ValueError("E1 与 Mate 封存边际不一致")
            pm = simultaneous["methods"]["tom_conditioned"]["pm"]
            rows["dual"].append((g, b, observer, membership[g], [ps, pm, pt],
                                 [actor in support, bool((wolfs - {actor}) & support), bool(wolfs & support)]))
    if mate:
        raise ValueError("存在未匹配的 Mate 封存行")
    return {"stage": stage, "rows": rows, "input": {
        "capsule_digest": e["capsule_digest"], "q_manifest_digest": e["q_manifest_digest"],
        "e1_manifest_digest": e["manifest_digest"], "teammate_manifest_digest": m["manifest_digest"],
        "publication_digest": e["publication_digest"], "fold_manifest_digest": fold_digest,
        "e1_oof_entry_present": "oof_predictions.jsonl" in e["file_table"],
        "publication_label_file_table_sha256": sha256_bytes(canonical_json_bytes({
            f"public/games/{g}.json": manifests["publication"]["file_table"][f"public/games/{g}.json"]
            for g in membership})),
        "inputs": {str(pin[name][0] / file): manifests[name]["file_table"][file]["sha256"]
                   for name, file in [*streams, ("publication", fold_file)]}}}


def formal_source():
    """绑定代码实字节和基线提交，使未提交的本地实现可复核。"""
    names = (Path(__file__), Path(e2.__file__), Path(teammate.__file__),
             Path(decision.__file__), ROOT / "werewolf/observer_dtrs/matrix_planner.py",
             ROOT / "werewolf/observer_dtrs/speech_runtime.py",
             ROOT / "scripts/evaluate_observer_dtrs_action_selection.py")
    return {"git_sha": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "source_sha256": {str(p.relative_to(ROOT)): sha256_bytes(p.read_bytes()) for p in names}}


def formal_provenance(data):
    return {**data["input"], **formal_source(), "python": platform.python_version(),
            "numpy": np.__version__, "master_seed": MASTER_SEED, "pcg": "PCG64", "replicates": REPLICATES,
            "risk_budget": BUDGET, "stability_quantile": .8, "g_min": MIN_GAMES,
            "orders_1_indexed": [250, 8000, 9500, 9750], "weight_dtype": "<u4", "weight_order": "C"}


def formal_populations(data, stage):
    if data["stage"] != stage:
        raise ValueError("载荷阶段与风险操作不一致")
    expected = ([(710, 1085, 3251), (1160, 3569, 14830)] if stage == 0
                else [(185, 307, 922), (292, 874, 3682)])
    result = {}
    for n, (name, size) in enumerate(zip(("single", "dual"), expected, strict=True), 1):
        rows = data["rows"][name]
        actual = (len({x[0] for x in rows}), len({tuple(x[:2]) for x in rows}), len(rows))
        if actual != size:
            raise ValueError(f"风险人口与预注册不符：{name} {actual} != {size}")
        result[name] = RiskPopulation(rows, n, stage)
    return result


def publish_selection(data, destination):
    pops = formal_populations(data, 0)
    record = formal_provenance(data)
    for name in ("dual", "single"):
        record[name] = select_point(pops[name])
        record[name]["population"] = pops[name].population
        record[name]["bootstrap"] = {**pops[name].binding, "verified_event_cuts": pops[name].verified}
        print(json.dumps({"population": name, "status": record[name]["status"],
                          "rule": record[name]["rule"], "pairs": record[name]["compatible_pairs"]}),
              file=sys.stderr, flush=True)
    record["status"] = "SELECTED" if all(record[k]["rule"] for k in pops) else "FAILED"
    fields = {k: record[k] for k in ("e1_manifest_digest", "teammate_manifest_digest", "capsule_digest",
                                     "publication_digest", "fold_manifest_digest")}
    artifact = publish_artifact(destination, manifest_fields={
        "artifact_type": decision.SELECTION_TYPE, "schema_version": decision.SELECTION_TYPE,
        "artifact_identity": destination.name, "selection_folds": list(SELECTION_FOLDS), **fields,
    }, files={"selection.json": canonical_json_bytes(record)})
    print(json.dumps({"manifest_digest": artifact.manifest_digest, "status": record["status"]}), flush=True)


def frozen_selection(selection_path, expected_digest):
    archive = open_artifact_envelope(selection_path, expected_artifact_type=decision.SELECTION_TYPE,
                                     expected_schema_version=decision.SELECTION_TYPE)
    if archive.manifest_digest != expected_digest or set(archive.manifest["file_table"]) != {"selection.json"}:
        raise ValueError("缺少已冻结的独立选择资产")
    record = json.loads(read_artifact_file(archive, "selection.json"))
    if record["status"] != "SELECTED" or any(record[k]["status"] != "SELECTED" for k in ("single", "dual")):
        raise ValueError(" 只有双狼及单狼均取得工作点才允许打开 Fold 4")
    return archive, record


def publish_diagnostic(data, destination, selection_path, expected_digest):
    archive, selection = frozen_selection(selection_path, expected_digest)
    record = formal_provenance(data)
    for key in ("e1_manifest_digest", "teammate_manifest_digest", "capsule_digest", "publication_digest",
                "fold_manifest_digest"):
        if record[key] != archive.manifest[key] or record[key] != selection[key]:
            raise ValueError("留出概率与冻结选择的部署血缘不符")
    for name, pop in formal_populations(data, 1).items():
        before = selection[name]
        r = before["rule"]
        kwargs = {k: r[k] for k in ("wolf_count", "alpha", "beta", "neg_enabled", "pos_enabled")}
        point = decision.RiskPoint(**kwargs)
        evaluation = evaluate_point(pop, point)
        shift = {}
        for d, items in evaluation["events"].items():
            shift[d] = [{"coverage_difference": item["coverage"] - previous["coverage"],
                         "risk_difference": None if item["risk"] is None else item["risk"] - previous["risk"],
                         "support_games_difference": item["support_games"] - previous["support_games"]}
                        for item, previous in zip(items, before["evaluation"]["events"][d], strict=True)]
        record[name] = {"rule": r, "population": pop.population,
                        "fold4": evaluation, "fold4_minus_oof": shift, "bootstrap": pop.binding}
    artifact = publish_artifact(destination, manifest_fields={
        "artifact_type": decision.DIAGNOSTIC_TYPE, "schema_version": decision.DIAGNOSTIC_TYPE,
        "artifact_identity": destination.name, "selection_manifest_digest": expected_digest,
    }, files={"diagnostic.json": canonical_json_bytes(record)})
    print(json.dumps({"manifest_digest": artifact.manifest_digest}), flush=True)


@dataclass(frozen=True)
class SharedThresholds:
    """双狼离线研究允许阈值对位于 0.5 的同一侧。"""
    beta_s: float
    alpha_s: float

    def __post_init__(self):
        if not decision.dual_thresholds_valid(self.beta_s, self.alpha_s):
            raise ValueError("双狼要求 0 ≤ beta < alpha ≤ 1 且 2*beta < alpha")

    def to_record(self):
        return {"beta": self.beta_s, "alpha": self.alpha_s}


FROZEN = SharedThresholds(teammate.THRESHOLDS.beta_s, teammate.THRESHOLDS.alpha_s)


def shared_cuts(probabilities, states, weights):
    """在同分块并集上分别扩张 NEG、POS，含各自的边界切点。"""
    count = len(teammate.EVENTS)
    columns = tuple(zip(probabilities.T.tolist(), teammate.event_hits(states), strict=True))
    for direction, endpoint in ((NEG, 0.), (POS, 1.)):
        blocks = {endpoint: [0] * (2 * count)}
        for event, (scores, truth) in enumerate(columns):
            for score, hit, weight in zip(scores, truth, weights, strict=True):
                block = blocks.setdefault(score, [0] * (2 * count))
                block[event] += weight
                if hit == (direction == NEG):
                    block[count + event] += weight
        yield direction, e2.cumulative_cuts(blocks, direction, count)


def feasible_cuts(cuts):
    event_stats = {event: {"supported": 0, "feasible": 0, "min_feasible": None, "max_feasible": None}
                   for event in teammate.EVENTS}
    tested, feasible = 0, []
    for cut in cuts:
        tested += 1
        accepted = []
        for event, mass, errors in zip(teammate.EVENTS, cut.mass, cut.errors, strict=True):
            stats = event_stats[event]
            stats["supported"] += mass > 0
            ok = e2.development._risk_met(mass, errors, teammate.BUDGET)
            accepted.append(ok)
            if ok:
                stats["feasible"] += 1
                if stats["min_feasible"] is None:
                    stats["min_feasible"] = stats["max_feasible"] = cut.threshold
                else:
                    stats["min_feasible"] = min(stats["min_feasible"], cut.threshold)
                    stats["max_feasible"] = max(stats["max_feasible"], cut.threshold)
        if all(accepted):
            feasible.append(cut)
    failures = {event: "no_support" if not stats["supported"] else "risk_budget_unmet"
                for event, stats in event_stats.items() if not stats["feasible"]}
    reason = None if feasible else "event_infeasible" if failures else "no_common_feasible_cut"
    return feasible, {"tested": tested, "common_feasible": len(feasible), "events": event_stats,
                      "event_failures": failures, "reason": reason}


def select_shared(probabilities, states, weights):
    feasible, diagnostics = {}, {}
    for direction, cuts in shared_cuts(probabilities, states, weights):
        feasible[direction], diagnostics[direction] = feasible_cuts(cuts)

    neg_cuts, pos_cuts = feasible[NEG], feasible[POS]
    i = pair_count = 0
    best_neg = best = best_key = None
    # NEG 可行切点升序，POS 从最小 alpha 开始扫描。每步保留相容的最优 NEG。
    for pos in reversed(pos_cuts):
        while i < len(neg_cuts) and 2 * neg_cuts[i].threshold < pos.threshold:
            candidate = neg_cuts[i]
            if best_neg is None or (-sum(candidate.mass), candidate.threshold) < (
                    -sum(best_neg.mass), best_neg.threshold):
                best_neg = candidate
            i += 1
        pair_count += i
        if best_neg is not None:
            key = (-sum(best_neg.mass) - sum(pos.mass), best_neg.threshold, -pos.threshold)
            if best_key is None or key < best_key:
                best, best_key = (best_neg, pos), key

    reason = None
    if best is None:
        reason = "direction_infeasible" if not neg_cuts or not pos_cuts else "no_ordered_pair"
    thresholds = SharedThresholds(best[0].threshold, best[1].threshold) if best else None
    result = {
        "feasible": best is not None, "reason": reason, "compatible_pairs": pair_count,
        "thresholds": thresholds.to_record() if thresholds else None,
        "directions": diagnostics,
        "selected": {direction: {"threshold": cut.threshold, "mass": dict(zip(teammate.EVENTS, cut.mass, strict=True)),
                                 "errors": dict(zip(teammate.EVENTS, cut.errors, strict=True))}
                     for direction, cut in zip((NEG, POS), best, strict=True)} if best else None,
        "optimized_mean_coverage": (-best_key[0] / (len(teammate.EVENTS) * sum(weights))) if best else None,
    }
    if reason == "no_ordered_pair":
        result["order_conflict"] = {"min_feasible_beta": neg_cuts[0].threshold,
                                    "max_feasible_alpha": pos_cuts[0].threshold}
    cut_lists = {direction: [cut.threshold for cut in cuts] for direction, cuts in feasible.items()}
    return thresholds, result, cut_lists


def match_predictions(partitions, folds, records):
    """原始四态标签按验收过的 PRE、游戏尝试及观察者身份联结。"""
    expected = {row.sample_id: (fold, row) for fold in folds for row in partitions[fold]
                if row.context.wolf_count == 2}
    matched, base, probabilities = [], [], []
    for record in records:
        key = tuple(record[name] for name in ("game_id", "boundary_id", "observer_id"))
        if key not in expected:
            raise ValueError(f"四态预测重复或不属于指定双狼分折人口：{key}")
        fold, row = expected.pop(key)
        ctx = row.context
        actual = (record["fold"], record["attempt_id"], record["prefix_digest"], record["step_index"],
                  record["acting_wolf"], tuple(record["alive_wolf_ids"]))
        binding = (fold, row.attempt_id, ctx.prefix_digest, ctx.step_index, ctx.acting_wolf, ctx.alive_wolf_ids)
        if binding != actual:
            raise ValueError(f"四态预测身份不匹配：{key}")
        if row.state4 is None:
            continue
        old = record["e1"]
        ps, pT = old["ps"], old["pT"]
        pm = record["methods"][teammate.TOM]["pm"]
        matched.append(e2.Prediction(row, ps, pT))
        base.append(tuple(old[field] for field in teammate.BASE_FIELDS))
        probabilities.append((ps, pm, pT))
    if expected:
        raise ValueError(f"缺少 {len(expected)} 条双狼预测，首条为 {next(iter(expected))}")
    return e2.Population(matched), np.asarray(base), np.asarray(probabilities)


def evaluate_scope(pop, base, probabilities, thresholds):
    rows = [item.sample for item in pop.rows]
    states = np.asarray([row.state4 for row in rows], dtype=int)
    report = {"population": teammate.four_state_support(rows)}
    labels_by_rule = []
    for method, rule in (("frozen", FROZEN), ("shared_six_risk", thresholds)):
        if rule is None:
            report[method] = None
            continue
        labels = teammate.regions(*probabilities.T, rule)
        labels_by_rule.append(labels)
        risk = teammate.risk_report(pop, states, labels, thresholds=rule)
        covered = sum(event["regions"][direction]["weight_units"]
                      for event in risk["events"].values() for direction in (NEG, POS))
        report[method] = {"thresholds": rule.to_record(), "risk": risk,
                          "both_negative_team_positive_commitment_conflict": risk["both_negative_team_positive_violations"],
                          "mean_coverage": covered / (len(teammate.EVENTS) * pop.total_units),
                          "matrix": teammate.matrix_report(rows, labels, teammate.interval_regions(base, rule))}

    report["frozen_to_shared_migration"] = None
    if thresholds is not None:
        old, new = labels_by_rule
        report["frozen_to_shared_migration"] = {
            event: {source: {target: pop.support((a == source) & (b == target)) for target in teammate.REGIONS}
                    for source in teammate.REGIONS}
            for event, a, b in zip(teammate.EVENTS, old.T, new.T, strict=True)
        }
    return report


def load_scope(archive, partitions, name, filename, folds, *, historical=True):
    records = (json.loads(line) for line in read_artifact_file(archive, filename).splitlines())
    pop, base, probabilities = match_predictions(partitions, folds, records)
    size = {"games": len(pop.games), "pres": len({row.sample.sample_id[:2] for row in pop.rows}),
            "records": len(pop.rows)}
    if historical and size != EXPECTED[name]:
        raise ValueError(f"{name} 双狼研究人口不符：{size}")
    return pop, base, probabilities


def single_wolf_study(partitions, e1_archive):
    data = json.loads(read_artifact_file(e1_archive, "results.json"))
    records = [json.loads(line) for line in read_artifact_file(e1_archive, "oof_predictions.jsonl").splitlines()]
    oof, _ = e2.match_oof(partitions, records, data["outer_selection"])
    training = [row for row in oof if row.wolf_count == 1 and row.sample.state is not None]
    model = teammate.probability.load_development_model(e1_archive.path)
    held = e2.frozen_predictions(
        [row for row in partitions[e2.development.EVALUATION_FOLD]
         if row.context.wolf_count == 1 and row.state is not None], model)
    budgets = e2.BUDGETS[e2.decision.MAIN_CONFIGURATION]
    selection = e2.select_thresholds(e2.direction_cuts(training), budgets, shared=True)
    if not selection["feasible"]:
        return {"selection": selection, "thresholds": None, "oof": None, "fold4": None}
    rule = e2.Thresholds(**selection["thresholds"])
    return {"selection": selection, "thresholds": {"beta": rule.beta_s, "alpha": rule.alpha_s},
            "oof": e2.evaluate_rule(e2.Population(training), rule, budgets, subgroups=False)["overall"],
            "fold4": e2.evaluate_rule(e2.Population(held), rule, budgets, subgroups=False)["overall"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    formal = parser.add_mutually_exclusive_group()
    formal.add_argument("--threshold-selection", type=Path, help="读入预检概率与原始标签并冻结 Fold 0–3 选择")
    formal.add_argument("--fold4-diagnostic", type=Path, help="应用指定的冻结工作点，单独封存留出报告")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-digest")
    parser.add_argument("--epoch35-q", type=Path)
    parser.add_argument("--q-digest")
    parser.add_argument("--e1", type=Path)
    parser.add_argument("--e1-digest")
    parser.add_argument("--teammate", type=Path)
    parser.add_argument("--teammate-digest")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.threshold_selection:
        publish_selection(json.load(sys.stdin), args.threshold_selection)
        return
    if args.fold4_diagnostic:
        if not args.selection or not args.selection_digest:
            parser.error("Fold 4 诊断需要已封存的选择路径和摘要")
        frozen_selection(args.selection, args.selection_digest)
        publish_diagnostic(json.load(sys.stdin), args.fold4_diagnostic, args.selection, args.selection_digest)
        return
    explicit = (args.epoch35_q, args.q_digest, args.e1, args.e1_digest, args.teammate, args.teammate_digest, args.output)
    if any(explicit) and not all(explicit):
        parser.error("Epoch 35 requires Q, E1 and teammate paths and digests plus --output")
    destination = args.output or DESTINATION
    if os.path.lexists(destination):
        raise FileExistsError(f"已有六向 Shared-risk Artifact：{destination}")
    archive = open_artifact_envelope(args.teammate or teammate.DESTINATION, expected_artifact_type=teammate.ARTIFACT_TYPE,
                                     expected_schema_version=teammate.ARTIFACT_TYPE)
    if archive.manifest_digest != (args.teammate_digest or TEAMMATE_DIGEST):
        raise ValueError("需要研究者指定的四态概率封存")
    models = json.loads(read_artifact_file(archive, "models.json"))
    if not args.epoch35_q and models[teammate.TOM]["lambda"] != .0001:
        raise ValueError("封存 ToM-conditioned 最终正则参数不符")
    dev = e2.development
    input_options = {"epoch35_q": (args.epoch35_q, args.q_digest)} if args.epoch35_q else {}
    partitions, lineage = dev.load_development(dev.DEVELOPMENT_FOLDS, build_samples=teammate.pre_samples, **input_options)
    if any(archive.manifest.get(key) != value for key, value in lineage.items()):
        raise ValueError("四态预测与 Development、Fold 或 Q 来源不符")

    oof = load_scope(archive, partitions, "oof", "oof_predictions.jsonl", dev.SELECTION_FOLDS,
                     historical=not args.epoch35_q)
    pop, _, probabilities = oof
    states = np.asarray([row.sample.state4 for row in pop.rows], dtype=int)
    thresholds, selection, cuts = select_shared(probabilities, states, pop.units)
    oof_report = evaluate_scope(*oof, thresholds)
    held = load_scope(archive, partitions, "fold4", "fold4_predictions.jsonl", (dev.EVALUATION_FOLD,),
                      historical=not args.epoch35_q)
    held_report = evaluate_scope(*held, thresholds)

    paths = (Path(__file__), Path(e2.__file__), Path(teammate.__file__))
    source = {"git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "file_sha256": {str(path.resolve().relative_to(ROOT)): sha256_bytes(path.read_bytes()) for path in paths}}
    identity = {**lineage, "teammate_manifest_digest": archive.manifest_digest, "source": source}
    single = None
    if args.epoch35_q:
        e1 = teammate.probability
        e1_archive = open_artifact_envelope(args.e1, expected_artifact_type=e1.ARTIFACT_TYPE,
                                            expected_schema_version=e1.ARTIFACT_TYPE)
        if (e1_archive.manifest_digest != args.e1_digest
                or archive.manifest["e1_manifest_digest"] != args.e1_digest
                or any(e1_archive.manifest.get(key) != value for key, value in lineage.items())):
            raise ValueError("队友预测、E1 和冻结 Q 的来源不一致")
        identity["e1_manifest_digest"] = e1_archive.manifest_digest
        single = single_wolf_study(partitions, e1_archive)
    results = {
        **identity, "scope": "development_internal_double_wolf_six_risk", "probability_method": teammate.TOM,
        "final_lambda": models[teammate.TOM]["lambda"], "selection": selection,
        "oof": oof_report, "fold4": held_report,
        "protocol": {"selection_folds": dev.SELECTION_FOLDS, "evaluation_fold": dev.EVALUATION_FOLD,
                     "budget": float(teammate.BUDGET), "support": "nonzero_weight_per_event_and_direction",
                     "weighting": "equal_game_within_successful_double_wolf_population",
                     "threshold_domain": "0 <= beta < alpha <= 1 and 2 * beta < alpha",
                     "boundary": "p <= beta NEG; p >= alpha POS",
                     "objective": "maximize_mean_coverage", "tie_break": ["smaller_beta", "larger_alpha"],
                     "single_wolf": {"thresholds": single["thresholds"] if single else FROZEN.to_record(),
                                     "self_team_equivalent": True, "teammate_applicable": False,
                                     "evaluated_in_this_study": single is not None}},
    }
    if single is not None:
        results["single_wolf"] = single
    published = publish_artifact(destination, manifest_fields={
        "artifact_type": ARTIFACT_TYPE, "schema_version": ARTIFACT_TYPE, "artifact_identity": destination.name, **identity,
    }, files={"results.json": canonical_json_bytes(results), "feasible_cuts.json": canonical_json_bytes(cuts)})
    print(json.dumps({"path": str(destination), "manifest_digest": published.manifest_digest,
                      "feasible": selection["feasible"], "thresholds": selection["thresholds"]}), flush=True)


if __name__ == "__main__":
    main()
