"""从已验证的 Canonical PRE 构造公开请求。"""

from werewolf.canonical_collection.public_history import PLAYER_IDS
from werewolf.structured_history import plan_structured_history
from werewolf.tom_llm.common import observer_seat, require, require_digest
from werewolf.tom_llm.prompt import (
    ASSETS, CONDITIONS, DISTRIBUTION_PROTOCOL, DISTRIBUTION_SYSTEM, SET_PROTOCOL, SET_SYSTEM, messages, public_history,
)
from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES

ROW_FIELDS = ("game_id", "boundary_id", "prefix_digest", "plan_digest", "observer")
RAW_LOCAL_MODELS = {
    "qwen3-raw": "qwen3",
    "yi-raw": "yi",
    "mistral-raw": "mistral",
    "glm4-raw": "glm4",
    "ministral-raw": "ministral",
    "gemma4-raw": "gemma4",
    "hunyuan7b-raw": "hunyuan7b",
}
SET_CONDITIONS = ("raw-non-thinking", *RAW_LOCAL_MODELS)
EXPANSION_RUNS = ("gemma4-raw", "hunyuan7b-raw")
SET_REPORT_METHODS = ("raw-non-thinking", "qwen3-raw", "mistral-raw", "glm4-raw", *EXPANSION_RUNS)
ORIGINAL_SET_REPORT = ("raw-non-thinking", "qwen3-raw", "yi-raw", "mistral-raw", "glm4-raw", "ministral-raw")
THINKING_PAIRS = {
    "qwen35-raw-thinking": "raw-non-thinking",
    "qwen3-raw-thinking": "qwen3-raw",
    "gemma4-raw-thinking": "gemma4-raw",
}
REGISTERED_RAW_CONDITIONS = {
    SET_PROTOCOL: (*SET_CONDITIONS, *THINKING_PAIRS),
    DISTRIBUTION_PROTOCOL: (*SET_REPORT_METHODS, *THINKING_PAIRS),
}


def public_tasks(prefixes, *, condition, history=None, protocol=None):
    remote_protocol = DEEPSEEK_RESPONSES.get(condition)
    if remote_protocol is not None:
        require(protocol == remote_protocol and history == "raw", "DeepSeek condition requires its frozen Raw protocol")
    if history is None:
        require(condition in CONDITIONS or condition in RAW_LOCAL_MODELS
                or condition in REGISTERED_RAW_CONDITIONS.get(protocol, ()), "unsupported Baseline condition")
        history = CONDITIONS[condition][0] if condition in CONDITIONS else "raw"
    registered = protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
    if registered:
        allowed = REGISTERED_RAW_CONDITIONS[protocol]
        require((condition in allowed or remote_protocol == protocol) and history == "raw",
                "prediction protocol requires a registered Raw condition")
        system = SET_SYSTEM if protocol == SET_PROTOCOL else DISTRIBUTION_SYSTEM
    else:
        system = (ASSETS / "system.txt").read_text(encoding="utf-8")
    for prefix in prefixes:
        plan = plan_structured_history(prefix)
        public = public_history(prefix, plan, history)
        for seat in prefix.alive_observer_ids:
            observer = PLAYER_IDS.index(seat)
            yield {"game_id": prefix.game_id, "boundary_id": prefix.boundary_id,
                   "prefix_digest": prefix.prefix_digest, "plan_digest": plan.plan_digest,
                   "observer": observer, "condition": condition,
                   "messages": messages(system, public, prefix.alive_observer_ids, observer, history, protocol=protocol),
                   **({"protocol": protocol} if registered else {})}


def validate_task(task, *, cloud_condition=None):
    require(type(task) is dict, "invalid public task fields")
    fields = set(ROW_FIELDS) | {"condition", "messages"}
    remote_protocol = DEEPSEEK_RESPONSES.get(cloud_condition)
    require(remote_protocol is None or task.get("protocol") == remote_protocol, "DeepSeek task protocol drift")
    if "protocol" in task:
        protocol = task["protocol"]
        require(type(protocol) is str and (protocol == remote_protocol
                or cloud_condition is None and task.get("condition") in REGISTERED_RAW_CONDITIONS.get(protocol, ())),
                "invalid public prediction task protocol")
        fields.add("protocol")
    require(set(task) == fields, "invalid public task fields")
    for field in ("prefix_digest", "plan_digest"):
        require_digest(task[field])
    require(all(type(task[k]) is str and task[k] for k in ("game_id", "boundary_id")), "missing task identity")
    observer_seat(task["observer"])
    require(task["condition"] == cloud_condition if cloud_condition is not None
            else task["condition"] in CONDITIONS or task["condition"] in RAW_LOCAL_MODELS
            or "protocol" in task and task["condition"] in THINKING_PAIRS,
            "unknown Baseline condition")
    payload = task["messages"]
    require(type(payload) is list and len(payload) == 2 and all(
        type(message) is dict and set(message) == {"role", "content"}
        and message["role"] == role and type(message["content"]) is str
        for message, role in zip(payload, ("system", "user"), strict=True)), "invalid public message envelope")
    return task
