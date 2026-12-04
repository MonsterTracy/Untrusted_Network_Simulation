"""同一公开事件序列的原文和 V1 动作呈现。"""

from pathlib import Path

from werewolf.artifact_io import canonical_json_bytes
from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.tom_llm.common import observer_seat, require

ASSETS = Path(__file__).with_name("assets")
CONDITIONS = {
    "raw-non-thinking": ("raw", False),
    "raw-thinking": ("raw", True),
    "structured-non-thinking": ("structured", False),
}

ACTION_DICTIONARY = (
    "V1 动作词典：point_as_werewolf、point_as_non_werewolf、point_as_villager、point_as_seer、"
    "point_as_witch 表示指认目标角色；check_as_non_werewolf、check_as_werewolf 表示声称查验结果；"
    "support、oppose 表示支持和反对；save、poison 表示声称救人和毒人；"
    "vote_intent、abstain_intent、no_commitment 表示投票意向、弃票意向和不承诺。"
)


def target_seats(observer):
    observer_seat(observer)
    return [player for i, player in enumerate(PLAYER_IDS) if i != observer]


def schema(observer):
    seats = target_seats(observer)
    number = {"type": "number", "minimum": 0, "maximum": 100}
    return {"type": "object", "additionalProperties": False, "required": ["weights"],
            "properties": {"weights": {"type": "object", "additionalProperties": False,
                                       "required": seats, "properties": {s: number for s in seats}}}}


def public_history(prefix, plan, history):
    require(history in ("structured", "raw"), "unknown public history")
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


def messages(system, public, alive, observer, history):
    if history == "structured":
        system = system.rstrip() + "\n\n" + ACTION_DICTIONARY
    seats = ", ".join(target_seats(observer))
    user = (f"观察者：{PLAYER_IDS[observer]}\n公开存活席：{', '.join(alive)}\n"
            f"公开事件 JSON：\n{public}\n\n"
            f"根键 weights 必须恰好包含以下六个键：{seats}。")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
