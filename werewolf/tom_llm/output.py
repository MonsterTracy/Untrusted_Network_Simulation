"""执行只记录模型输出，均匀替代和平滑由离线评价处理。"""

import math

from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.tom_llm.common import observer_seat, require, strict_json
from werewolf.tom_llm.prompt import OUTPUTS

EPSILON = 1e-6
SUM_TOLERANCE = .001


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _normalize(values, task):
    if any(value < 0 for value in values):
        return None, "negative_value"
    if task["output"] == "probability":
        if any(value > 1 for value in values):
            return None, "invalid_probability"
        total = math.fsum(values)
        if abs(total - 1) > SUM_TOLERANCE + 2 * math.ulp(1.):
            return None, "invalid_sum"
    else:
        maximum = max(values)
        if maximum == 0:
            return None, "all_zero_weight"
        values = [value / maximum for value in values]
        total = math.fsum(values)
    p = [value / total for value in values]
    p.insert(observer_seat(task["observer"]), 0.)
    return p, None


def parse_task_output(content, task, *, finish_reason):
    def result(failure, raw=None, p=None):
        return {"status": "invalid" if failure else "valid", "failure_type": failure,
                "raw_values": raw, "probability": p}

    if finish_reason != "stop":
        return result("length" if finish_reason == "length" else "invalid_finish")
    if content is None or content == "":
        return result("empty_or_refusal")
    if type(content) is not str:
        return result("invalid_json")
    try:
        value = strict_json(content)
    except ValueError:
        return result("invalid_json")
    field = OUTPUTS[task["output"]]
    seats = [player for i, player in enumerate(PLAYER_IDS) if i != task["observer"]]
    if (type(value) is not dict or set(value) != {field}
            or type(value[field]) is not dict or set(value[field]) != set(seats)):
        return result("invalid_seats_or_fields")
    raw = [value[field][seat] for seat in seats]
    if not all(_finite(v) for v in raw):
        return result("nonfinite_or_nonnumeric")
    p, failure = _normalize(raw, task)
    return result(failure, raw, p)


def validate_prediction(record, task):
    require(set(record) == {"status", "failure_type", "raw_values", "probability"}, "invalid prediction record")
    raw = record["raw_values"]
    if raw is None:
        require(record["probability"] is None and record["status"] == "invalid"
                and record["failure_type"] in {
                    "length", "invalid_finish", "empty_or_refusal", "invalid_json",
                    "invalid_seats_or_fields", "nonfinite_or_nonnumeric",
                }, "invalid response without numeric values")
    else:
        require(type(raw) is list and len(raw) == 6 and all(_finite(v) for v in raw), "invalid raw values")
        p, failure = _normalize(raw, task)
        require(p == record["probability"] and failure == record["failure_type"]
                and record["status"] == ("invalid" if failure else "valid"), "prediction normalization drift")
