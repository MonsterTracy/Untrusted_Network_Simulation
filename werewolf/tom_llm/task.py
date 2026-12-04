"""从已验证的 Canonical PRE 构造公开请求。"""

from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.structured_history import plan_structured_history
from werewolf.tom_llm.common import observer_seat, require, require_digest
from werewolf.tom_llm.prompt import ASSETS, CONDITIONS, messages, public_history

ROW_FIELDS = ("game_id", "boundary_id", "prefix_digest", "plan_digest", "observer")
RAW_LOCAL_MODELS = {
    "qwen3-raw": "qwen3",
    "yi-raw": "yi",
    "mistral-raw": "mistral",
    "glm4-raw": "glm4",
    "ministral-raw": "ministral",
}


def public_tasks(prefixes, *, condition, history=None):
    if history is None:
        require(condition in CONDITIONS or condition in RAW_LOCAL_MODELS, "unsupported Baseline condition")
        history = CONDITIONS[condition][0] if condition in CONDITIONS else "raw"
    system = (ASSETS / "system.txt").read_text(encoding="utf-8")
    for prefix in prefixes:
        plan = plan_structured_history(prefix)
        public = public_history(prefix, plan, history)
        for seat in prefix.alive_observer_ids:
            observer = PLAYER_IDS.index(seat)
            yield {"game_id": prefix.game_id, "boundary_id": prefix.boundary_id,
                   "prefix_digest": prefix.prefix_digest, "plan_digest": plan.plan_digest,
                   "observer": observer, "condition": condition,
                   "messages": messages(system, public, prefix.alive_observer_ids, observer, history)}


def validate_task(task, *, cloud_condition=None):
    require(type(task) is dict and set(task) == set(ROW_FIELDS) | {"condition", "messages"}, "invalid public task fields")
    for field in ("prefix_digest", "plan_digest"):
        require_digest(task[field])
    require(all(type(task[k]) is str and task[k] for k in ("game_id", "boundary_id")), "missing task identity")
    observer_seat(task["observer"])
    require(task["condition"] == cloud_condition if cloud_condition is not None
            else task["condition"] in CONDITIONS or task["condition"] in RAW_LOCAL_MODELS,
            "unknown Baseline condition")
    payload = task["messages"]
    require(type(payload) is list and len(payload) == 2 and all(
        type(message) is dict and set(message) == {"role", "content"}
        and message["role"] == role and type(message["content"]) is str
        for message, role in zip(payload, ("system", "user"), strict=True)), "invalid public message envelope")
    return task
