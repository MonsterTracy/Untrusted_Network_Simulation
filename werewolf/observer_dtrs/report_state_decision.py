"""把一致的报告事件概率划分为两层可引用的认知方向。"""

from dataclasses import asdict, dataclass
import json
from math import fsum, isclose

import numpy as np

from werewolf.artifact_io import open_artifact_envelope, read_artifact_file
from werewolf.observer_dtrs.decision import Region


ARTIFACT_TYPE = "observer_dtrs_report_state_risk"
MAIN_CONFIGURATION = "main"
EVENTS = ("speaker_hit", "team_hit")
NEG, BND, POS = Region.NEG.value, Region.BND.value, Region.POS.value
REGIONS = (NEG, BND, POS)
JOINT_REGIONS = ("NN", "NB", "NP", "BB", "BP", "PP")
SELECTION_TYPE = "threshold_selection_manifest"
DIAGNOSTIC_TYPE = "fold4_diagnostic_report"
EVENT_TYPES = ("Self", "Mate", "Team")


def _is_probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def event_probabilities(record, wolf_count):
    """接受第一轮的联合概率记录并核对事件包含关系和单狼结构零。"""
    q0, q1, q2, ps, pT = (record[key] for key in ("q0", "q1", "q2", "ps", "pT"))
    if (not all(map(_is_probability, (q0, q1, q2, ps, pT)))
            or not isclose(fsum((q0, q1, q2)), 1, rel_tol=0, abs_tol=1e-12)
            or ps != q2 or pT != q1 + q2 or wolf_count not in (1, 2)
            or (wolf_count == 1 and q1 != 0)):
        raise ValueError("报告状态概率不满足联合概率或单狼结构约束")
    return ps, pT


def _region(p, beta, alpha):
    if beta is not None and p <= beta:
        return NEG
    if p >= alpha:
        return POS
    return BND


def dual_thresholds_valid(beta, alpha):
    return _is_probability(beta) and _is_probability(alpha) and 0 <= beta < alpha <= 1 and 2 * beta < alpha


@dataclass(frozen=True, slots=True)
class RiskPoint:
    """第 3 层共享工作点。单狼允许显式关闭 NEG。"""

    wolf_count: int
    beta: float | None
    alpha: float
    neg_enabled: bool = True
    pos_enabled: bool = True

    def __post_init__(self):
        if (type(self.wolf_count) is not int or self.wolf_count not in (1, 2)
                or type(self.neg_enabled) is not bool or self.pos_enabled is not True
                or not _is_probability(self.alpha)):
            raise ValueError("工作点狼数、方向或概率无效")
        if self.wolf_count == 2:
            if not self.neg_enabled or not dual_thresholds_valid(self.beta, self.alpha):
                raise ValueError("双狼工作点要求 0 ≤ beta < alpha ≤ 1 且 2*beta < alpha")
        elif self.neg_enabled:
            if not _is_probability(self.beta) or not self.beta < self.alpha:
                raise ValueError("单狼双向工作点要求 0 ≤ beta < alpha ≤ 1")
        elif self.beta is not None:
            raise ValueError("禁用单狼 NEG 时 beta 必须为 null")

    def region(self, probability):
        return _region(probability, self.beta, self.alpha)

    def to_record(self):
        return asdict(self)


def label_conflicts(labels):
    """直接审计三列实际判断，独立于工作点合法性。"""
    labels = np.asarray(labels).reshape(-1, 3)
    if not np.isin(labels, REGIONS).all():
        raise ValueError("双狼输出包含无效区域")
    order = np.where(labels == POS, 2, np.where(labels == BND, 1, 0))
    return ((labels[:, :2] == NEG).all(axis=1) & (labels[:, 2] == POS),
            (order[:, :2] > order[:, 2:]).any(axis=1))


def m3_report_regions(panel, *, wolf_count, point):
    """应用冻结三支工作点，或用 0.5 对自身、队友边际作二支划分。"""
    if wolf_count not in (1, 2) or (point is not None and point.wolf_count != wolf_count):
        raise ValueError("M3 工作点与存活狼人数不匹配")
    rows = {}
    for seat, row in panel.items():
        probabilities = (row["ps"], row["pm"], row["pT"]) if wolf_count == 2 else (row["ps"],)
        if not all(_is_probability(value) for value in probabilities):
            raise ValueError("M3 边际概率无效")
        if point is not None:
            regions = tuple(point.region(p) for p in probabilities)
        else:
            hits = tuple(p >= 0.5 for p in probabilities[:2])
            if wolf_count == 2:
                hits += (any(hits),)
            regions = tuple(POS if hit else NEG for hit in hits)
        rows[seat] = regions
    if wolf_count == 2 and rows and any(check.any() for check in label_conflicts(tuple(rows.values()))):
        raise ValueError("M3 自身、队友和团队区域违反事件包含关系")
    return rows


def pre_regions(panel, point, *, alive_wolves, day):
    """给出绝对命题及直接许可，单狼 Team 保留为 Self 的同义展示。"""
    wolves = tuple(sorted(alive_wolves))
    if len(wolves) != point.wolf_count:
        raise ValueError("工作点狼数与 PRE 不一致")
    records = {}
    for seat, row in panel.items():
        ds = point.region(row["ps"])
        directions = ((ds, point.region(row["pm"]), point.region(row["pT"]))
                      if point.wolf_count == 2 else (ds, "N/A", ds))
        for event, region in zip(EVENT_TYPES, directions, strict=True):
            counted = point.wolf_count == 2 or event == "Self"
            records[(seat, wolves, day, event)] = {
                "region": region, "counted": counted, "direct_permission": region in (NEG, POS),
            }
    return records


@dataclass(frozen=True, slots=True)
class Thresholds:
    beta_s: float
    alpha_s: float
    beta_T: float
    alpha_T: float

    def __post_init__(self):
        pairs = ((self.beta_s, self.alpha_s), (self.beta_T, self.alpha_T))
        if any(not (_is_probability(beta) and _is_probability(alpha) and beta < .5 < alpha)
               for beta, alpha in pairs):
            raise ValueError("阈值须满足 0 ≤ beta < 0.5 < alpha ≤ 1")
        if self.beta_s < self.beta_T or self.alpha_s < self.alpha_T:
            raise ValueError("自身 NEG 与 POS 阈值均须大于或等于狼队的对应阈值")

    @classmethod
    def shared(cls, beta, alpha):
        return cls(beta, alpha, beta, alpha)

    @property
    def is_shared(self):
        return self.beta_s == self.beta_T and self.alpha_s == self.alpha_T

    def regions(self, ps, pT):
        return _region(ps, self.beta_s, self.alpha_s), _region(pT, self.beta_T, self.alpha_T)

    def to_record(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FrozenSharedRule:
    thresholds: Thresholds
    rule_manifest_digest: str
    probability_manifest_digest: str


def load_shared_rule(path, *, probability_manifest_digest):
    """读取主预算下发布的共享规则，并绑定同一份概率模型产物。"""
    artifact = open_artifact_envelope(path, expected_artifact_type=ARTIFACT_TYPE,
                                     expected_schema_version=ARTIFACT_TYPE)
    if artifact.manifest["probability_manifest_digest"] != probability_manifest_digest:
        raise ValueError("冻结规则与概率模型 Artifact 不匹配")
    rules = json.loads(read_artifact_file(artifact, "rules.json"))
    selected = rules[MAIN_CONFIGURATION]["shared"]
    if not selected["feasible"]:
        raise ValueError("主预算下没有可发布的 Shared-risk 阈值")
    thresholds = Thresholds(**selected["thresholds"])
    if not thresholds.is_shared:
        raise ValueError("在线主规则要求共享阈值")
    return FrozenSharedRule(thresholds, artifact.manifest_digest, probability_manifest_digest)


def decide_pre(panel, rule):
    """使用 predict_pre 的当前 PRE 输出，每次独立确定观察者认知方向。"""
    if not isinstance(rule, FrozenSharedRule) or not rule.thresholds.is_shared:
        raise TypeError("在线决策需要已发布的 Shared-risk 规则")
    result = {key: panel[key] for key in ("game_id", "boundary_id", "prefix_digest", "step_index",
                                         "acting_wolf", "alive_wolf_ids")}
    wolf_count = len(result["alive_wolf_ids"])
    observers = {}
    for seat, record in panel["observers"].items():
        ps, pT = event_probabilities(record, wolf_count)
        ds, dT = rule.thresholds.regions(ps, pT)
        decisions = tuple(zip(EVENTS, (ds, dT), strict=True))
        observers[seat] = {"observer_id": seat, "ps": ps, "pT": pT, "ds": ds, "dT": dT,
                           "permitted_premises": {event: region == POS for event, region in decisions if region != BND},
                           "unresolved_premises": [event for event, region in decisions if region == BND]}
    return {**result, "rule_manifest_digest": rule.rule_manifest_digest,
            "probability_manifest_digest": rule.probability_manifest_digest, "observers": observers}
