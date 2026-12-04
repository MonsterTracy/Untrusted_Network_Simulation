"""BW100 权重和嫌疑集合校验。原始回包仍由 Journal 保存。"""

from decimal import Context, Decimal, InvalidOperation, localcontext
import math

from werewolf.tom_llm.common import observer_seat, require, strict_json
from werewolf.tom_llm.prompt import SET_PROTOCOL, schema, target_seats

EPSILON = 1e-6
POSITIVE = "valid_positive_sum"
ZERO = "valid_all_zero"
INVALID = "invalid"
NONEMPTY_SET = "valid_nonempty_set"
EMPTY_SET = "valid_empty_set"
FULL_SET = "valid_full_set"
SET_STATUSES = (NONEMPTY_SET, EMPTY_SET, FULL_SET)


def _prediction(values, observer):
    raw = [str(v) for v in values]
    if any(not 0 <= v <= 100 for v in values):
        return {"status": INVALID, "failure_type": "out_of_range", "raw_values": raw, "probability": None}
    maximum = max(values)
    if maximum == 0:
        probability = [1/6] * 6
    else:
        # 比例转换在尺度缩放后进行，极小的正权重仍属于正和状态。
        with localcontext(Context(prec=34)):
            scaled = [float(v / maximum) for v in values]
        total = math.fsum(scaled)
        probability = [v / total for v in scaled]
    probability.insert(observer_seat(observer), 0.)
    return {"status": POSITIVE if maximum else ZERO, "failure_type": None,
            "raw_values": raw, "probability": probability}


_NO_NUMBERS = {"length", "invalid_finish", "empty_or_refusal", "invalid_json",
               "invalid_seats_or_fields", "nonfinite_or_nonnumeric"}


def _valid_set(suspects, observer):
    field = schema(observer, protocol=SET_PROTOCOL)["properties"]["suspects"]
    return (type(suspects) is list and len(suspects) <= field["maxItems"]
            and all(type(seat) is str and seat in field["items"]["enum"] for seat in suspects)
            and len(set(suspects)) == len(suspects))


def _set_prediction(suspects, observer):
    from werewolf.tom.dataset import belief_target

    q, _ = belief_target(observer, tuple(sorted(suspects)), "success")
    probability = q.double()
    probability /= probability.sum()
    status = EMPTY_SET if not suspects else FULL_SET if len(suspects) == 6 else NONEMPTY_SET
    return {"status": status, "failure_type": None, "suspects": suspects, "probability": probability.tolist()}


def parse_task_output(content, task, *, finish_reason):
    set_based = task.get("protocol") == SET_PROTOCOL

    def invalid(reason):
        field = "suspects" if set_based else "raw_values"
        return {"status": INVALID, "failure_type": reason, field: None, "probability": None}

    if finish_reason != "stop":
        return invalid("length" if finish_reason == "length" else "invalid_finish")
    if content is None or isinstance(content, str) and not content.strip():
        return invalid("empty_or_refusal")
    if type(content) is not str:
        return invalid("invalid_json")
    if set_based:
        try:
            value = strict_json(content)
        except ValueError:
            return invalid("invalid_json")
        if type(value) is not dict or set(value) != {"suspects"} or not _valid_set(value["suspects"], task["observer"]):
            return invalid("invalid_seats_or_fields")
        return _set_prediction(value["suspects"], task["observer"])
    try:
        value = strict_json(content, number=Decimal, nonfinite=Decimal)
    except InvalidOperation:
        return invalid("nonfinite_or_nonnumeric")
    except ValueError:
        return invalid("invalid_json")
    seats = target_seats(task["observer"])
    if (type(value) is not dict or set(value) != {"weights"}
            or type(value["weights"]) is not dict or set(value["weights"]) != set(seats)):
        return invalid("invalid_seats_or_fields")
    values = [value["weights"][seat] for seat in seats]
    if not all(type(v) is Decimal and v.is_finite() for v in values):
        return invalid("nonfinite_or_nonnumeric")
    return _prediction(values, task["observer"])


def validate_prediction(record, task):
    if task.get("protocol") == SET_PROTOCOL:
        require(set(record) == {"status", "failure_type", "suspects", "probability"}, "invalid Set prediction record")
        suspects = record["suspects"]
        if suspects is None:
            require(record["status"] == INVALID and record["probability"] is None
                    and record["failure_type"] in _NO_NUMBERS - {"nonfinite_or_nonnumeric"}, "invalid Set failure record")
        else:
            require(_valid_set(suspects, task["observer"]) and _set_prediction(suspects, task["observer"]) == record,
                    "Set normalization drift")
        return
    require(set(record) == {"status", "failure_type", "raw_values", "probability"}, "invalid prediction record")
    raw = record["raw_values"]
    if raw is None:
        require(record["status"] == INVALID and record["probability"] is None
                and record["failure_type"] in _NO_NUMBERS, "invalid response without numeric values")
        return
    require(type(raw) is list and len(raw) == 6 and all(type(v) is str for v in raw), "invalid raw values")
    try:
        values = [Decimal(v) for v in raw]
    except InvalidOperation as error:
        raise ValueError("invalid recorded decimal") from error
    require(all(v.is_finite() for v in values) and _prediction(values, task["observer"]) == record,
            "prediction normalization drift")


def output_counts(predictions, *, protocol=None):
    set_based = protocol == SET_PROTOCOL
    counts = dict.fromkeys((*SET_STATUSES, INVALID) if set_based else (POSITIVE, ZERO, INVALID), 0)
    failures = {}
    sizes = dict.fromkeys(map(str, range(7)), 0)
    for pred in predictions:
        status = pred["status"]
        counts[status] += 1
        if status == INVALID:
            reason = pred["failure_type"]
            failures[reason] = failures.get(reason, 0) + 1
        elif set_based:
            sizes[str(len(pred["suspects"]))] += 1
    n = sum(counts.values())
    if set_based:
        empty, full, invalid = counts[EMPTY_SET], counts[FULL_SET], counts[INVALID]
        return {"received": n, "nonempty_partial": counts[NONEMPTY_SET], "empty_set": empty, "full_set": full,
                "invalid": invalid, "valid_rate": (n - invalid) / n if n else None,
                "empty_set_rate": empty / n if n else None, "full_set_rate": full / n if n else None,
                "set_size_counts": sizes, "invalid_by_reason": failures}
    pos, zero, invalid = counts[POSITIVE], counts[ZERO], counts[INVALID]
    return {"received": n, "positive_sum": pos, "all_zero": zero, "invalid": invalid,
            "schema_range_valid_rate": (pos + zero)/n if n else None,
            "positive_sum_rate": pos/n if n else None, "all_zero_rate": zero/n if n else None,
            "other_failure_rate": invalid/n if n else None, "invalid_by_reason": failures}
