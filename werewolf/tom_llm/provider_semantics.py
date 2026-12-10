"""云端运行配置和原生响应合同；可能送达的请求不得自动重发。"""

from dataclasses import dataclass
from decimal import Decimal
import re

from werewolf.tom_llm.common import digest, require, strict_json
from werewolf.tom_llm.prompt import DISTRIBUTION_PROTOCOL, SET_PROTOCOL


# 认证只发送到预先登记的官方接口。
PROVIDERS = {
    "deepseek": ("chat_completions", "https://api.deepseek.com/chat/completions",
                 "deepseek-flash", "DEEPSEEK_API_KEY", {"low", "high", "max"}),
    "openai": ("responses", "https://api.openai.com/v1/responses",
               "gpt-6.2-sol", "OPENAI_API_KEY", {"low", "medium", "high", "xhigh", "max"}),
    "gemini": ("generate_content",
               "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
               "gemini-3.8-flash", "GEMINI_API_KEY", {"low", "medium", "high"}),
}
SPEC_FIELDS = {
    "run_id", "provider", "interface", "endpoint", "request_model", "expected_response_identity",
    "history", "reasoning", "input_token_budget", "max_output_tokens", "timeout_seconds", "credential_env",
}
DECODE_RULE = "native_bw100"
DEEPSEEK_DOCUMENTED_VERSION = "DeepSeek-V4.1-Flash-1017"
DEEPSEEK_RESPONSES = {
    "deepseek-flash-set-nt": SET_PROTOCOL,
    "deepseek-flash-distribution-nt": DISTRIBUTION_PROTOCOL,
}
DEEPSEEK_PRICES = {
    "off_peak": ("0.003", "0.15", "0.6"),
    "peak": ("0.006", "0.3", "1.2"),
}


class NotExecuted(RuntimeError):
    """连接前失败或明确拒绝；只能在显式恢复时再次尝试。"""


class OutcomeUnknown(RuntimeError):
    """可能已经送达，保留证据并停止，不伪造预测。"""


@dataclass(frozen=True, init=False)
class CloudSpec:
    """只接纳获批模型族、原生接口和发送选项。"""

    _record: dict

    def __init__(self, record):
        require(type(record) is dict and set(record) == SPEC_FIELDS, "unexpected cloud model fields")
        require(type(record["provider"]) is str and record["provider"] in PROVIDERS, "unsupported provider")
        interface, endpoint, model, credential, reasoning = PROVIDERS[record["provider"]]
        actual = record["request_model"]
        require(type(actual) is str and (actual == model or record["provider"] == "openai"
                and re.fullmatch(r"gpt-6\.2-sol-\d{4}-\d{2}-\d{2}", actual) is not None),
                "unsupported request model")
        require((record["interface"], record["endpoint"], record["credential_env"]) ==
                (interface, endpoint, credential), "provider endpoint/interface/credential drift")
        run_id, history = record["run_id"], record["history"]
        require(type(run_id) is str and re.fullmatch(r"[a-z][a-z0-9-]{0,62}", run_id) is not None
                and run_id not in ("raw-thinking", "raw-non-thinking", "structured-non-thinking", "epoch35", "uniform"),
                "invalid cloud run id")
        require(run_id not in DEEPSEEK_RESPONSES, "reserved DeepSeek Responses run id")
        require(history == "raw" or history == "structured" and record["provider"] == "deepseek",
                "unsupported provider history")
        expected = record["expected_response_identity"]
        version_patterns = {
            "deepseek": re.escape(DEEPSEEK_DOCUMENTED_VERSION),
            "openai": r"gpt-6\.2-sol-\d{4}-\d{2}-\d{2}",
            "gemini": r"(?:models/)?gemini-3\.8-flash(?:-[a-zA-Z0-9.]{1,24})?",
        }
        version_pattern = version_patterns[record["provider"]]
        require(type(expected) is str and (expected == actual or actual == model
                and re.fullmatch(version_pattern, expected) is not None),
                "expected response identity must name the configured model family")
        require(type(record["reasoning"]) is str and record["reasoning"] in reasoning, "unsupported reasoning effort")
        require(all(type(record[k]) is int and record[k] > 0 for k in
                    ("input_token_budget", "max_output_tokens", "timeout_seconds")), "invalid cloud budget")
        input_budget, output_budget = record["input_token_budget"], record["max_output_tokens"]
        if record["provider"] == "deepseek":
            require(output_budget <= 393216 and input_budget + output_budget <= 1_000_000,
                    "DeepSeek context/output budget exceeded")
        elif record["provider"] == "openai":
            require(16 <= output_budget <= 128000 and input_budget <= 922000, "OpenAI token budget exceeded")
        else:
            require(output_budget <= 65536 and input_budget <= 1048576, "Gemini token budget exceeded")
        object.__setattr__(self, "_record", dict(record))

    @property
    def key(self):
        return self._record["run_id"]

    @property
    def digest(self):
        return digest(self._record)

    def record(self):
        return dict(self._record)

    def execution(self):
        r = self._record
        return {"response_decoder": DECODE_RULE, "input_token_budget": r["input_token_budget"],
                "decoding": {"max_tokens": r["max_output_tokens"]}, "reasoning": r["reasoning"],
                "http_timeout_seconds": r["timeout_seconds"]}

    def request(self, messages, schema, execution):
        r = self._record
        limit = execution["decoding"]["max_tokens"]
        effort = execution["reasoning"]
        if r["provider"] == "deepseek":
            return {"model": r["request_model"], "messages": messages, "stream": False,
                    "thinking": {"type": "enabled"}, "reasoning_effort": effort,
                    "top_p": 1, "max_tokens": limit, "response_format": {"type": "json_object"}}
        if r["provider"] == "openai":
            return {"model": r["request_model"], "input": messages, "stream": False, "background": False,
                    "store": False, "truncation": "disabled", "reasoning": {"effort": effort},
                    "max_output_tokens": limit, "text": {"format": {"type": "json_schema",
                        "name": "bounded_suspicion_weights", "strict": True, "schema": schema}}}
        return {"systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
                "contents": [{"role": "user", "parts": [{"text": messages[1]["content"]}]}],
                "generationConfig": {"candidateCount": 1, "maxOutputTokens": limit,
                    "thinkingConfig": {"thinkingLevel": effort}, "responseMimeType": "application/json",
                    "responseJsonSchema": schema}}


class DeepSeekResponsesSpec(CloudSpec):
    """冻结两个非思考条件的原生 Responses 接口与计费证据。"""

    def __init__(self, record):
        require(type(record) is dict and set(record) == SPEC_FIELDS, "unexpected DeepSeek Responses fields")
        require(type(record["run_id"]) is str and record["run_id"] in DEEPSEEK_RESPONSES,
                "unknown DeepSeek Responses condition")
        fixed = {"provider": "deepseek", "interface": "responses", "endpoint": "https://api.deepseek.com/responses",
                 "request_model": "deepseek-flash", "history": "raw", "reasoning": "none",
                 "max_output_tokens": 512, "credential_env": "DEEPSEEK_API_KEY"}
        require(all(record[key] == value for key, value in fixed.items())
                and record["expected_response_identity"] in ("deepseek-flash", DEEPSEEK_DOCUMENTED_VERSION),
                "DeepSeek Responses identity or request settings drift")
        require(type(record["input_token_budget"]) is int and 0 < record["input_token_budget"] <= 1_000_000 - 512
                and type(record["timeout_seconds"]) is int and record["timeout_seconds"] > 0,
                "invalid DeepSeek Responses budget")
        object.__setattr__(self, "_record", dict(record))

    @property
    def protocol(self):
        return DEEPSEEK_RESPONSES[self.key]

    def execution(self):
        return {**super().execution(), "response_decoder": "deepseek_flash_responses",
                "documented_model_version": DEEPSEEK_DOCUMENTED_VERSION,
                "decoding": {"temperature": 0, "max_tokens": 512},
                "price_snapshot": {"date": "2026-12-11", "currency": "USD", "per_million": {
                    tier: dict(zip(("cached_input", "uncached_input", "output"), rates, strict=True))
                    for tier, rates in DEEPSEEK_PRICES.items()}}}

    def request(self, messages, schema, execution):
        return {"model": self._record["request_model"], "input": messages, "reasoning": {"effort": "none"},
                "temperature": execution["decoding"]["temperature"],
                "max_output_tokens": execution["decoding"]["max_tokens"],
                "stream": False, "tools": [], "tool_choice": "none",
                "text": {"format": {"type": "json_schema", "name": "suspicion_set" if self.protocol == SET_PROTOCOL
                                    else "bounded_suspicion_weights", "schema": schema}}}


def open_cloud_spec(record):
    if type(record) is dict and record.get("provider") == "deepseek" and record.get("interface") == "responses":
        return DeepSeekResponsesSpec(record)
    return CloudSpec(record)


def _deepseek_responses(body, spec, execution):
    status, output = body.get("status"), body.get("output")
    require(body.get("object") == "response" and status in ("completed", "incomplete")
            and body.get("error") is None and type(output) is list and not body.get("tools")
            and body.get("tool_choice") in (None, "none"), "invalid DeepSeek Responses envelope")
    reply_id, model = body.get("id"), body.get("model")
    require(type(reply_id) is str and bool(reply_id.strip()), "missing provider response id")
    require(model == spec.record()["expected_response_identity"], "provider model/version identity mismatch")
    created, temperature, maximum = (body.get(k) for k in ("created_at", "temperature", "max_output_tokens"))
    effort = _usage_details(body, "reasoning").get("effort")
    text_format = _usage_details(body, "text").get("format")
    require((created is None or type(created) is int and created >= 0)
            and (temperature is None or type(temperature) in (int, float) and temperature == 0)
            and (maximum is None or type(maximum) is int and maximum == 512)
            and effort in (None, "none") and (text_format is None or type(text_format) is dict),
            "DeepSeek Responses execution evidence mismatch")
    details = body.get("incomplete_details")
    if status == "incomplete":
        require(type(details) is dict and details.get("reason") in ("max_output_tokens", "content_filter"),
                "unrecognized DeepSeek incomplete reason")
    else:
        require(details is None, "unexpected DeepSeek completed details")
    require(len(output) == 1 or status == "incomplete" and not output, "invalid DeepSeek final message count")
    content = None
    if output:
        message = output[0]
        require(type(message) is dict and message.get("type") == "message" and message.get("role") == "assistant"
                and message.get("phase") in (None, "final_answer")
                and message.get("status") in (None, "completed", status)
                and type(message.get("content")) is list
                and (message["content"] or status == "incomplete"),
                "invalid DeepSeek final assistant message")
        texts = []
        for part in message["content"]:
            require(type(part) is dict, "invalid DeepSeek final content part")
            if part.get("type") == "output_text":
                require(type(part.get("text")) is str, "invalid DeepSeek final text")
                texts.append(part["text"])
                continue
            require(len(message["content"]) == 1 and part.get("type") == "refusal"
                    and type(part.get("refusal")) is str,
                    "invalid DeepSeek final content part")
        if texts:
            content = "".join(texts)
    native = body.get("usage")
    usage, reasoning, costs = {}, None, None
    if native is not None:
        require(type(native) is dict and not any(_usage_details(native, "server_tool_use").values()),
                "invalid DeepSeek Responses usage or unexpected tool use")
        fields = ("input_tokens", "output_tokens", "total_tokens")
        inputs, outputs, total = (native.get(k) for k in fields)
        require(all(type(x) is int for x in (inputs, outputs, total))
                and 0 < inputs <= execution["input_token_budget"] and 0 <= outputs <= 512
                and total == inputs + outputs, "invalid DeepSeek Responses token usage")
        usage = dict(zip(fields, (inputs, outputs, total), strict=True))
        reasoning = _usage_details(native, "output_tokens_details").get("reasoning_tokens")
        require(reasoning is None or type(reasoning) is int and reasoning == 0, "unexpected DeepSeek reasoning tokens")
        if reasoning is not None:
            usage["reasoning_tokens_native"] = reasoning
        cache = _usage_details(native, "input_tokens_details").get("cached_tokens")
        if cache is not None:
            require(type(cache) is int and 0 <= cache <= inputs, "invalid DeepSeek cached token usage")
            usage["cached_input_tokens"] = cache
            usage["uncached_input_tokens"] = inputs - cache
            counts = (cache, inputs - cache, outputs)
            costs = {tier: str(sum(Decimal(rate) * n for rate, n in zip(rates, counts, strict=True)) / 1_000_000)
                     for tier, rates in DEEPSEEK_PRICES.items()}
    fingerprint = body.get("system_fingerprint")
    require(fingerprint is None or type(fingerprint) is str, "invalid DeepSeek system fingerprint")
    reason = details["reason"] if details is not None else None
    return reply_id, None if reason == "content_filter" else content, "length" if reason == "max_output_tokens" else "stop", usage, {
        "provider": "deepseek", "model_identity": model, "requested_model": spec.record()["request_model"],
        "documented_model_version": DEEPSEEK_DOCUMENTED_VERSION, "response_model": model, "response_id": reply_id,
        "created_at": created, "reasoning": {"effort": effort}, "temperature": temperature, "max_output_tokens": maximum,
        "status": status, "incomplete_details": details, "native_usage": native, "reasoning_tokens": reasoning,
        "system_fingerprint": fingerprint, "text_format": text_format, "estimated_cost_usd": costs,
    }


def _usage_details(value, name):
    details = value.get(name)
    require(details is None or type(details) is dict, "invalid provider token details")
    return details or {}


def _deepseek(body):
    choices = body.get("choices")
    require(body.get("object") == "chat.completion" and type(choices) is list and len(choices) == 1,
            "invalid DeepSeek response envelope")
    choice = choices[0]
    require(type(choice) is dict and type(choice.get("index")) is int and choice["index"] == 0,
            "invalid DeepSeek choice")
    message = choice.get("message")
    require(type(message) is dict and message.get("role") == "assistant" and "content" in message,
            "invalid DeepSeek assistant message")
    require(not message.get("tool_calls") and not message.get("server_tool_calls") and not message.get("function_call"),
            "unexpected DeepSeek tool output")
    reason = choice.get("finish_reason")
    require(reason in ("stop", "length", "content_filter"), "unexpected DeepSeek terminal reason")
    for field in ("content", "reasoning_content", "refusal"):
        require(message.get(field) is None or type(message[field]) is str, "invalid DeepSeek message text")
    content = None if reason == "content_filter" or message.get("refusal") is not None else message["content"]
    native = body.get("usage")
    require(type(native) is dict and not any((_usage_details(native, "server_tool_use")).values()),
            "invalid DeepSeek usage or unexpected tool use")
    hit, miss = native.get("prompt_cache_hit_tokens"), native.get("prompt_cache_miss_tokens")
    if hit is not None or miss is not None:
        require(type(hit) is int and type(miss) is int and min(hit, miss) >= 0
                and hit + miss == native.get("prompt_tokens"), "DeepSeek cache accounting mismatch")
    usage = {
        "input_tokens": native.get("prompt_tokens"), "output_tokens": native.get("completion_tokens"),
        "total_tokens": native.get("total_tokens"), "cached_input_tokens": hit,
        "reasoning_tokens_native": _usage_details(native, "completion_tokens_details").get("reasoning_tokens"),
    }
    return (body.get("id"), body.get("model"), content, "length" if reason == "length" else "stop",
            {"finish_reason": reason, "system_fingerprint": body.get("system_fingerprint")}, native, usage)


def _openai(body):
    status, items = body.get("status"), body.get("output")
    require(body.get("object") == "response" and status in ("completed", "incomplete")
            and body.get("error") is None and type(items) is list and not body.get("tools"),
            "invalid OpenAI response envelope")
    if status == "incomplete":
        details = body.get("incomplete_details")
        require(type(details) is dict and details.get("reason") in ("max_output_tokens", "content_filter"),
                "unexpected OpenAI incomplete reason")
        reason = details["reason"]
    else:
        require(body.get("incomplete_details") is None, "unexpected completed OpenAI response details")
        reason = None
    messages = []
    for item in items:
        require(type(item) is dict and item.get("type") in ("message", "reasoning"),
                "unexpected OpenAI output item/tool")
        if item["type"] != "message":
            continue
        require(item.get("role") == "assistant" and type(item.get("content")) is list,
                "invalid OpenAI assistant message")
        require(item.get("status") == "completed" or status == "incomplete"
                and item.get("status") == "incomplete", "invalid OpenAI message status")
        messages.append(item["content"])
    require(len(messages) == 1 or status == "incomplete" and not messages, "invalid OpenAI message count")
    texts, refused = [], False
    for part in messages[0] if messages else ():
        require(type(part) is dict and part.get("type") in ("output_text", "refusal"),
                "invalid OpenAI content part")
        if part["type"] == "output_text":
            require(type(part.get("text")) is str, "invalid OpenAI output text")
            texts.append(part["text"])
        else:
            require(type(part.get("refusal")) is str, "invalid OpenAI refusal text")
            refused = True
    native = body.get("usage")
    require(type(native) is dict, "invalid OpenAI usage")
    inputs = _usage_details(native, "input_tokens_details")
    usage = {
        "input_tokens": native.get("input_tokens"), "output_tokens": native.get("output_tokens"),
        "total_tokens": native.get("total_tokens"), "cached_input_tokens": inputs.get("cached_tokens"),
        "cache_write_tokens": inputs.get("cache_write_tokens"),
        "reasoning_tokens_native": _usage_details(native, "output_tokens_details").get("reasoning_tokens"),
    }
    finish = "length" if reason == "max_output_tokens" else "stop"
    content = None if refused or reason == "content_filter" else "".join(texts)
    return (body.get("id"), body.get("model"), content, finish,
            {"status": status, "incomplete_reason": reason, "service_tier": body.get("service_tier")}, native, usage)


def _gemini(body):
    candidates = body.get("candidates", [])
    require(type(candidates) is list and len(candidates) <= 1, "invalid Gemini candidate count")
    texts = []
    if candidates:
        candidate = candidates[0]
        require(type(candidate) is dict and candidate.get("index", 0) == 0, "invalid Gemini candidate")
        reason = candidate.get("finishReason")
        require(reason in ("STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST",
                           "PROHIBITED_CONTENT", "SPII", "OTHER"), "unexpected Gemini terminal reason")
        require(not candidate.get("groundingMetadata") and not candidate.get("urlContextMetadata"),
                "unexpected Gemini grounding output")
        content = candidate.get("content")
        if content is not None:
            require(type(content) is dict and content.get("role") == "model" and type(content.get("parts")) is list,
                    "invalid Gemini model message")
            for part in content["parts"]:
                require(type(part) is dict and type(part.get("text")) is str
                        and set(part) <= {"text", "thought", "thoughtSignature"}
                        and type(part.get("thought", False)) is bool, "invalid Gemini text part or unexpected tool")
                if not part.get("thought"):
                    texts.append(part["text"])
        require(reason != "STOP" or content is not None, "missing Gemini model message")
        stop = {"finish_reason": reason}
    else:
        feedback = body.get("promptFeedback")
        require(type(feedback) is dict and feedback.get("blockReason") in
                ("SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY"),
                "Gemini response has neither a candidate nor a recognized prompt block")
        reason = feedback["blockReason"]
        stop = {"prompt_block_reason": reason}
    native = body.get("usageMetadata")
    require(type(native) is dict and native.get("toolUsePromptTokenCount", 0) == 0,
            "invalid Gemini usage or unexpected tool use")
    native_input, total = native.get("promptTokenCount"), native.get("totalTokenCount")
    require(type(native_input) is int and type(total) is int and total >= native_input,
            "invalid Gemini total token count")
    answer, thoughts = native.get("candidatesTokenCount"), native.get("thoughtsTokenCount")
    if answer is not None and thoughts is not None:
        require(type(answer) is int and type(thoughts) is int and answer + thoughts == total - native_input,
                "Gemini candidate/thought accounting mismatch")
    usage = {"input_tokens": native_input, "output_tokens": total - native_input, "total_tokens": total,
             "answer_tokens_native": answer, "reasoning_tokens_native": thoughts,
             "cached_input_tokens": native.get("cachedContentTokenCount")}
    return (body.get("responseId"), body.get("modelVersion"), "".join(texts) if reason in ("STOP", "MAX_TOKENS") else None,
            "length" if reason == "MAX_TOKENS" else "stop", stop, native, usage)


def decode_response(raw, spec, execution):
    """核验原生信封和记账，交回最终文本与原生证据。"""
    body = strict_json(raw)
    require(type(body) is dict, "invalid provider response")
    if isinstance(spec, DeepSeekResponsesSpec):
        return _deepseek_responses(body, spec, execution)
    r = spec.record()
    decoder = {"deepseek": _deepseek, "openai": _openai, "gemini": _gemini}[r["provider"]]
    reply_id, identity, content, finish, native_stop, native, usage = decoder(body)
    require(type(reply_id) is str and bool(reply_id.strip()), "missing provider response id")
    require(identity == r["expected_response_identity"], "provider model/version identity mismatch")
    require(all(v is None or type(v) is str for v in native_stop.values()), "invalid provider response metadata")
    limit = execution["decoding"]["max_tokens"]
    inputs, outputs, total = (usage[k] for k in ("input_tokens", "output_tokens", "total_tokens"))
    require(all(type(n) is int for n in (inputs, outputs, total))
            and 0 < inputs <= execution["input_token_budget"] and 0 <= outputs <= limit
            and total == inputs + outputs, "provider token usage invalid or over budget")
    usage = {k: v for k, v in usage.items() if v is not None}
    for name, value in usage.items():
        maximum = inputs if name in ("cached_input_tokens", "cache_write_tokens") else outputs
        if name not in ("input_tokens", "output_tokens", "total_tokens"):
            require(type(value) is int and 0 <= value <= maximum, "invalid provider usage breakdown")
    return reply_id, content, finish, usage, {
        "provider": r["provider"], "model_identity": identity, "native_usage": native, **native_stop,
    }
