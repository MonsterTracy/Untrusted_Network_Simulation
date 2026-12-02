"""同一公开事件序列的原文和 V1 动作呈现。"""

from pathlib import Path

from werewolf.artifact_io import canonical_json_bytes
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.tom_llm.common import observer_seat, require

ASSETS = Path(__file__).with_name("assets")
HISTORIES = ("structured", "raw")
OUTPUTS = {"probability": "probabilities", "weight": "weights"}


def schema(observer, output):
    observer_seat(observer)
    seats = [player for i, player in enumerate(PLAYER_IDS) if i != observer]
    number = {"type": "number", "minimum": 0}
    if output == "probability":
        number["maximum"] = 1
    field = OUTPUTS[output]
    return {"type": "object", "additionalProperties": False, "required": [field],
            "properties": {field: {"type": "object", "additionalProperties": False,
                                   "required": seats, "properties": {s: number for s in seats}}}}


def public_history(prefix, plan, history):
    require(history in HISTORIES, "unknown public history")
    actions = {}
    if history == "structured":
        for token in plan.tokens:
            if token.token_type == "speech_action":
                actions.setdefault(token.event_id, []).append({
                    "source": token.source, "action": token.action, "target": token.target,
                })
    events = []
    for event in prefix.public_event_history.events:
        row = event.to_record()
        if event.event_type == "public_speech":
            raw = row.pop("raw_text")
            row["content"] = raw if history == "raw" else actions.get(event.event_id, [])
        events.append(row)
    return canonical_json_bytes(events).decode("utf-8")


def messages(system, public, alive, observer, output):
    rule = ("六值在 0 到 1 之间且总和为一。" if output == "probability" else
            "六值均非负，至少一个大于零。程序会归一化相对权重，不要求总和为一。")
    example = {seat: (.166667 if output == "probability" else 1)
               for seat in schema(observer, output)["properties"][OUTPUTS[output]]["required"]}
    format_example = canonical_json_bytes({OUTPUTS[output]: example}).decode("utf-8")
    user = (f"观察者：{PLAYER_IDS[observer]}\n公开存活席：{', '.join(alive)}\n"
            f"公开事件 JSON：\n{public}\n\n{rule}\n只输出这一结构的 JSON（数值仅为格式示例）：{format_example}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
