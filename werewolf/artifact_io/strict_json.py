"""共享严格 JSON 解析，拒绝重复键和非标准数值常量。"""

import json
from typing import Any


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")

def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def strict_json(data):
    return json.loads(data, object_pairs_hook=_reject_duplicate_keys,
                      parse_constant=_reject_json_constant)
