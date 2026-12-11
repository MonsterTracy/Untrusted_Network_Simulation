"""单一请求执行器：顺序发送、追加日志、未知结果停止及结束封存。"""

from base64 import b64encode
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from email.utils import parsedate_to_datetime
import fcntl
from hashlib import sha256
import http.client
import math
import os
import re
import ssl
import stat
import time
from urllib.parse import urlparse

from werewolf.artifact_io import canonical_json_bytes,canonical_jsonl_bytes,publish_artifact,verify_artifact,sha256_bytes
from werewolf.artifact_io.canonical import _fsync_directory
from werewolf.tom_llm.common import digest,require,strict_json
from werewolf.tom_llm.experiment import API_SMOKE_SCOPE, safe_path
from werewolf.tom_llm.multimodel import source_identity
from werewolf.tom_llm.model_spec import input_limit, wire
from werewolf.tom_llm.output import INVALID, output_counts, parse_task_output, validate_prediction
from werewolf.tom_llm.task import ROW_FIELDS
from werewolf.tom_llm.provider_semantics import (
    CloudSpec, DEEPSEEK_DOCUMENTED_VERSION, DeepSeekResponsesSpec, NotExecuted, OutcomeUnknown, decode_response,
)


class HttpTransport:
    """正式与 Mock 共用传输；不使用 SDK、代理、重定向或自动重试。"""
    def __init__(self, endpoint, *, timeout=120, alive_check=None):
        u = urlparse(endpoint)
        require(u.scheme=='http' and u.hostname=='127.0.0.1' and u.port and u.path in ('','/')
                and not u.query and not u.fragment and not u.username,'loopback endpoint required')
        self.port = u.port
        self.timeout = timeout
        self.alive_check = alive_check

    def send(self, request, task_id):
        binding = None
        if self.alive_check:
            try:
                binding = self.alive_check()
                require(binding is not None,'listener ownership proof missing')
            except Exception as error:
                raise NotExecuted('owned listener unavailable before send: '+str(error)) from error
        c = http.client.HTTPConnection('127.0.0.1',self.port,timeout=self.timeout)
        pinned = None
        try:
            try:
                c.connect()
            except OSError as error:
                raise NotExecuted('connect failed before transmission') from error
            c.auto_open = 0  # 禁止 http.client 在验证后换连接。
            if self.alive_check:
                try:
                    pinned = c.sock.dup()
                    endpoints = (pinned.getsockname(),pinned.getpeername())
                    self.alive_check(pinned,binding)
                except Exception as error:
                    raise NotExecuted('connected listener unverified before send: '+str(error)) from error
            body = {k:v for k,v in request.items() if k!='extra_body'}
            require(not set(body)&set(request['extra_body']),'wire extra-body collision')
            body.update(request['extra_body'])
            reply,raw = None,None
            try:
                c.request('POST','/v1/chat/completions',body=canonical_json_bytes(body),
                          headers={'Content-Type':'application/json','X-Request-Id':task_id})
                reply = c.getresponse();raw = reply.read(8*1024**2+1)
                if self.alive_check:
                    self.alive_check(None,binding)
                    require((pinned.getsockname(),pinned.getpeername())==endpoints,
                            'response connection changed')
                require(len(raw)<=8*1024**2,'response too large')
                if reply.status!=200:
                    raise OutcomeUnknown('HTTP status '+str(reply.status))
                return raw.decode('utf-8')
            except Exception as error:
                unknown = error if isinstance(error,OutcomeUnknown) else OutcomeUnknown(
                    'request may have reached model; no automatic resend: '+str(error))
                # 归属检查或 HTTP 状态失败时，响应仅供审计，不能作为有效预测。
                unknown.response_body = raw
                unknown.http_status = reply.status if reply is not None else None
                if unknown is error:
                    raise
                raise unknown from error
        finally:
            c.close()
            if pinned is not None:
                pinned.close()


SAFE_RESPONSE_HEADERS = ("x-request-id", "x-goog-request-id", "openai-version", "date", "retry-after")


def _redact_credential(raw, secret):
    if secret in raw:
        raw, redacted = raw.replace(secret, b"[REDACTED]"), True
    else:
        redacted = False
    if b"\\u" in raw:
        try:
            decoded = canonical_json_bytes(strict_json(raw))
        except (ValueError, UnicodeError, RecursionError):
            return raw, redacted
        if secret in decoded:
            return decoded.replace(secret, b"[REDACTED]"), True
    return raw, redacted


class HttpsTransport:
    """官方单一 HTTPS 交换，仅将安全元数据交给日志。"""

    def __init__(self, spec, *, credentials=None):
        require(isinstance(spec, CloudSpec), "validated cloud configuration required")
        require(not isinstance(spec, DeepSeekResponsesSpec) or credentials is None,
                "DeepSeek Responses credentials must come from DEEPSEEK_API_KEY")
        r = spec.record()
        self.endpoint = urlparse(r["endpoint"])
        self.timeout = r["timeout_seconds"]
        self.provider = r["provider"]
        self.responses = isinstance(spec, DeepSeekResponsesSpec)
        self.model = r["request_model"]
        name = r["credential_env"]
        self._key = os.environ.get(name, "")
        if not self._key and credentials is not None:
            from dotenv import dotenv_values

            path = safe_path(credentials)
            try:
                parent = path.parent.stat()
                require(parent.st_uid == os.getuid() and stat.S_IMODE(parent.st_mode) == 0o700,
                        "credential directory must be owned by the execution user with mode 700")
                with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), encoding="utf-8") as stream:
                    mode = os.fstat(stream.fileno())
                    require(stat.S_ISREG(mode.st_mode) and mode.st_uid == os.getuid()
                            and stat.S_IMODE(mode.st_mode) == 0o600,
                            "credential file must be owned by the execution user with mode 600")
                    self._key = dotenv_values(stream=stream, interpolate=False).get(name) or ""
            except (OSError, UnicodeError):
                raise ValueError(f"{spec.key}: cannot load credential file for {name}") from None
        require(re.fullmatch(r"[A-Za-z0-9_.~-]+", self._key) is not None,
                f"{spec.key}: credential {name} is missing or invalid")

    def send(self, request, task_id):
        return self._exchange("POST", self.endpoint.path, body=canonical_json_bytes(request), task_id=task_id)

    def metadata(self):
        """只做本厂商模型目录查询，输出可追溯的非敏感模型字段。"""
        path = {
            "deepseek": "/models", "openai": f"/v1/models/{self.model}", "gemini": f"/v1beta/models/{self.model}",
        }[self.provider]
        reply = self._exchange("GET", path)
        require(not reply["credential_redacted"], "untrusted provider metadata")
        body = strict_json(reply["body"])
        require(type(body) is dict, "invalid provider metadata response")
        if self.provider == "deepseek":
            candidates = body.get("data")
            require(type(candidates) is list, "invalid DeepSeek model list")
            matching = [row for row in candidates if type(row) is dict and row.get("id") == self.model]
            require(len(matching) == 1, "configured DeepSeek model is absent from the account model list")
            body = matching[0]
        field, expected = ("name", f"models/{self.model}") if self.provider == "gemini" else ("id", self.model)
        require(body.get(field) == expected, "provider metadata model identity mismatch")
        fields = ("id", "name", "version", "displayName", "context_window", "max_output_tokens",
                  "inputTokenLimit", "outputTokenLimit")
        result = {k: body[k] for k in fields if k in body and type(body[k]) in (int, str)}
        if self.provider == "deepseek":
            result["documented_version"] = DEEPSEEK_DOCUMENTED_VERSION
        return {"provider": self.provider, "request_model": self.model, "metadata": result}

    def _exchange(self, method, path, *, body=None, task_id=None):
        auth = {"x-goog-api-key": self._key} if self.provider == "gemini" else {"Authorization": "Bearer " + self._key}
        headers = {"Content-Type": "application/json", **auth}
        if self.provider == "openai" and task_id is not None:
            headers["X-Client-Request-Id"] = task_id
        connection = http.client.HTTPSConnection(self.endpoint.hostname, timeout=self.timeout,
                                                 context=ssl.create_default_context())
        try:
            connection.connect()
        except OSError:
            connection.close()
            raise NotExecuted("cloud connection failed before sending") from None
        connection.auto_open = 0
        receipt = {"response_headers": {}, "credential_redacted": False}
        secret = self._key.encode("ascii")
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            receipt["http_status"] = response.status
            for name in SAFE_RESPONSE_HEADERS:
                value = response.getheader(name)
                if value is not None:
                    receipt["credential_redacted"] |= self._key in value
                    receipt["response_headers"][name] = value.replace(self._key, "[REDACTED]")
            max_bytes = 8 * 1024**2
            partial = False
            try:
                raw = response.read(max_bytes + 1)
            except http.client.IncompleteRead as error:
                raw, partial = error.partial, True
            too_large = len(raw) > max_bytes
            safe_raw, redacted = _redact_credential(raw, secret)
            receipt["credential_redacted"] |= redacted
            safe_raw = safe_raw[:max_bytes]
            try:
                receipt["body"] = safe_raw.decode("utf-8")
            except UnicodeDecodeError:
                receipt["response_body_base64"] = b64encode(safe_raw).decode("ascii")
                raise ValueError("non-UTF8 provider response") from None
            if partial or too_large:
                receipt["body_incomplete"] = True
                raise ValueError("incomplete or oversized provider response")
        except Exception:
            error = OutcomeUnknown("cloud response unavailable after send; no automatic resend")
            error.evidence = receipt
            raise error from None
        finally:
            connection.close()
        if receipt["http_status"] != 200:
            error_cls = OutcomeUnknown
            if self.responses and response.status == 429 and not receipt["credential_redacted"]:
                error_cls = NotExecuted
            elif response.status in (401, 403, 429):
                try:
                    rejection = strict_json(receipt["body"])
                except ValueError:
                    rejection = None
                if type(rejection) is dict and type(rejection.get("error")) is dict:
                    error_cls = NotExecuted
            error = error_cls(f"cloud HTTP status {response.status}")
            error.evidence = receipt
            raise error
        return receipt


def _responses_request_evidence(task, request, execution):
    return {"task_id": digest(task), "task_identity_digest": digest([task[k] for k in ROW_FIELDS]),
            "request_digest": digest(request), "prompt_digest": digest(request["input"]),
            "schema_digest": digest(request["text"]["format"]["schema"]),
            "requested_model": request["model"], "documented_model_version": execution["documented_model_version"],
            "reasoning": request["reasoning"], "temperature": request["temperature"],
            "max_output_tokens": request["max_output_tokens"]}


def _retry_after_ns(receipt):
    value = receipt.get("response_headers", {}).get("retry-after")
    if receipt.get("http_status") != 429 or value is None:
        return None
    if value.isascii() and value.isdecimal() and len(value) <= 12:
        return receipt["at_unix_ns"] + int(value) * 10**9
    try:
        date = parsedate_to_datetime(value)
        require(date.tzinfo is not None, "Retry-After date has no time zone")
        return int(date.timestamp() * 10**9)
    except (ValueError, OverflowError):
        raise ValueError("invalid Retry-After; review before dispatch") from None


def prediction_row(raw, task, spec, execution, elapsed, *, receipt=None):
    """只接纳与当前单请求链路对应、模型及记账可验证的回包。"""
    if isinstance(spec, CloudSpec):
        require(receipt is not None and receipt.get("http_status") == 200
                and receipt.get("credential_redacted") is False
                and not receipt.get("body_incomplete")
                and type(receipt.get("response_headers")) is dict
                and set(receipt["response_headers"]) <= set(SAFE_RESPONSE_HEADERS)
                and all(type(v) is str for v in receipt["response_headers"].values()),
                "untrusted cloud response metadata")
        reply_id, content, finish, usage, provider_response = decode_response(raw, spec, execution)
        prediction = parse_task_output(content, task, finish_reason=finish)
        row = {**{k: task[k] for k in ROW_FIELDS}, "task_digest": digest(task),
                "prediction": prediction, "usage": usage,
                "elapsed_seconds": elapsed, "reply_id": reply_id, "provider_response": provider_response,
                "final_text": content}
        if isinstance(spec, DeepSeekResponsesSpec):
            request = wire(task, spec, execution)
            expected = request["text"]["format"]
            echoed = provider_response["text_format"]
            require(echoed is None or echoed.get("type") == "json_schema"
                    and all(echoed[key] == expected[key] for key in ("schema", "name") if key in echoed),
                    "DeepSeek Responses schema echo mismatch")
            row.update(request_evidence=_responses_request_evidence(task, request, execution),
                       http_status=receipt["http_status"], response_body_sha256=sha256_bytes(raw.encode("utf-8")),
                       parse_status=prediction["status"], legal_output=prediction["status"] != INVALID)
        return row
    body = strict_json(raw)
    require(type(body) is dict and body.get("model") == spec.record()["model"]
            and type(body.get("id")) is str and bool(body["id"])
            and type(body.get("choices")) is list and len(body["choices"]) == 1,
            "reply model/identity/choices mismatch")
    choice = body["choices"][0]
    require(type(choice) is dict and type(choice.get("message")) is dict
            and ("index" not in choice or type(choice["index"]) is int and choice["index"] == 0),
            "invalid single request response envelope")
    message = choice["message"]
    require(message.get("role") == "assistant", "reply message must have assistant role")
    finish_reason = choice.get("finish_reason")
    require(type(finish_reason) is str and bool(finish_reason.strip()), "invalid reply finish_reason")
    content = message.get("content")
    refusal = message.get("refusal")
    require((content is None or type(content) is str) and (refusal is None or type(refusal) is str),
            "reply content and refusal must be text or null")
    total_usage = body.get("usage")
    require(type(total_usage) is dict, "token usage invalid")
    usage = {a: total_usage.get(b) for a, b in
             (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens"))}
    require(all(type(v) is int and v >= 0 for v in usage.values())
            and 0 < usage["input_tokens"] <= input_limit(execution)
            and usage["output_tokens"] <= execution["decoding"]["max_tokens"]
            and usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"], "token usage invalid")
    details = total_usage.get("completion_tokens_details")
    if details is not None:
        require(type(details) is dict, "invalid native completion token details")
        native = {f"{key}_tokens_native": details[f"{key}_tokens"] for key in ("reasoning", "answer")
                  if details.get(f"{key}_tokens") is not None}
        require(all(type(n) is int and n >= 0 for n in native.values())
                and sum(native.values()) <= usage["output_tokens"], "invalid native completion token counts")
        usage.update(native)
    prediction = parse_task_output(None if refusal is not None else content, task, finish_reason=finish_reason)
    result = {**{k: task[k] for k in ROW_FIELDS},
            "task_digest": digest(task), "prediction": prediction, "usage": usage,
            "elapsed_seconds": elapsed, "reply_id": body["id"]}
    if "reasoning_boundary_ids" in execution:
        start_id, end_id = execution["reasoning_boundary_ids"]
        ids = choice.get("token_ids")
        prompt_ids = body.get("prompt_token_ids")
        end = ids.index(end_id) if isinstance(ids, list) and end_id in ids else None
        start = ids.index(start_id) if isinstance(ids, list) and start_id in ids else None
        suffix = prompt_ids[-7:] if isinstance(prompt_ids, list) else None
        result.update(finish_reason=finish_reason,
                      reasoning_present=bool(message.get("reasoning") or message.get("reasoning_content")),
                      reasoning_boundaries={"start_index": start, "end_index": end, "prompt_suffix_ids": suffix})
    return result


def _journal_path(run):
    directory = run.root / "journal" if run.record["scope"] == API_SMOKE_SCOPE else run.root
    return safe_path(directory / "requests.jsonl")


class Journal:
    """每进程只读一次历史，之后在内存维护状态；每条事件追加并 fsync。"""
    def __init__(self, run):
        self.run = run
        self.cloud = isinstance(run.spec, CloudSpec)
        self.timed = self.cloud or "reasoning_boundary_ids" in run.record["execution"]
        self.responses = isinstance(run.spec, DeepSeekResponsesSpec)
        self.path = _journal_path(run)
        self.ids = run.record['task_digests']
        self.rows = []
        self.reply_ids = set()
        self.current = 'pending'
        self.received = None
        self.attempt = 0
        self.attempts = 0
        self.logical_requests = 0
        self.last_rejection = None
        self.smoke_transport_failure = None
        self.outcomes = Counter()
        self.sequence = 0
        self.previous = '0'*64
        self.first_dispatch_at_ns = None
        self.last_event_at_ns = None
        self.byte_digest = sha256()
        self.last_wire_digest = None
        self.replacement = None
        self.replacement_bindings = []
        raw = self.path.read_bytes() if self.path.exists() else b''
        require(not raw or raw.endswith(b'\n'),'partial journal tail; stop without automatic repair/resend')
        for line in raw.splitlines(keepends=True):
            event = strict_json(line)
            self._apply(event,replay=True)
            self.byte_digest.update(line)

    def _apply(self, event, *, replay=False):
        fields = {'sequence','previous','run_digest','task_id','kind','attempt','payload','event_digest'}
        require(set(event)==fields and event['event_digest']==digest({k:v for k,v in event.items() if k!='event_digest'})
                and event['sequence']==self.sequence and event['previous']==self.previous
                and event['run_digest']==self.run.artifact.manifest_digest,'journal ownership/order/hash drift')
        require(len(self.rows)<len(self.ids) and event['task_id']==self.ids[len(self.rows)],
                'journal task coverage/order drift')
        kind = event['kind'];payload = event['payload']
        if self.timed:
            at = payload.get("at_unix_ns")
            require(type(at) is int and at > 0, "missing event timestamp")
            self.last_event_at_ns = at
        if kind=='dispatch':
            replacing = self.current == "replacement_ready"
            require(self.current in ('pending','not_executed','replacement_ready') and event['attempt']==self.attempt+1,
                    'unknown/received/completed task cannot be dispatched again')
            if self.run.record["scope"] == API_SMOKE_SCOPE:
                require(self.attempt == 0, "API Smoke permits one attempt per task")
            fields = {"wire_digest", "at_unix_ns"} if self.timed else {"wire_digest"}
            if self.responses:
                fields.add("request_evidence")
            require(set(payload) == fields, 'dispatch wire identity missing')
            if self.cloud:
                limit = self.run.record["budget"]["request_limit"]
                require(self.attempts - self.outcomes["not_executed"] - self.outcomes["replacement_dispatches"]
                        - replacing < limit, "cloud request limit reached")
            if self.timed and self.first_dispatch_at_ns is None:
                self.first_dispatch_at_ns = at
            if self.responses:
                require(self.attempts < self.run.record["budget"]["physical_attempt_limit"],
                        "physical attempt limit reached")
                evidence = payload["request_evidence"]
                require(evidence.get("task_id") == event["task_id"]
                        and evidence.get("request_digest") == payload["wire_digest"], "DeepSeek dispatch identity drift")
                if self.run.tasks is not None:
                    task = self.run.tasks[len(self.rows)]
                    request = wire(task, self.run.spec, self.run.record["execution"])
                    require(evidence == _responses_request_evidence(task, request, self.run.record["execution"]),
                            "DeepSeek dispatch evidence drift")
                if replacing:
                    require(payload["wire_digest"] == self.replacement_bindings[-1]["wire_digest"],
                            "replacement Wire differs from the original")
                    self.outcomes["replacement_dispatches"] += 1
                if self.last_rejection is not None:
                    deadline = _retry_after_ns(self.last_rejection)
                    require(deadline is None or at >= deadline, "Retry-After has not elapsed")
                self.logical_requests += self.attempt == 0
                self.last_rejection = None
            if not self.responses and replay and self.run.tasks is not None:
                require(payload['wire_digest']==digest(wire(self.run.tasks[len(self.rows)],self.run.spec,self.run.record["execution"])),
                        'dispatched wire differs from task/model')
            self.last_wire_digest = payload["wire_digest"]
            self.current = 'dispatched';self.attempt = event['attempt'];self.attempts += 1
        else:
            require(event['attempt']==self.attempt,'attempt identity drift')
            if kind == "replacement_authorized":
                from werewolf.tom_llm.responses_recovery import read_authority, replacement_binding

                require(self.responses and set(payload) == {"authorization_digest", "binding", "at_unix_ns"},
                        "invalid replacement authorization event")
                authority = read_authority(self.run, payload["authorization_digest"])
                require(payload["binding"] == replacement_binding(self), "replacement journal binding mismatch")
                if self.replacement is None:
                    require(authority["binding"] == payload["binding"], "initial replacement journal binding mismatch")
                    self.replacement = {**authority, "authorization_digest": payload["authorization_digest"]}
                require(self.replacement["authorization_digest"] == payload["authorization_digest"]
                        and len(self.replacement_bindings) < authority["max_replacements"],
                        "replacement authorization changed or exhausted")
                self.replacement_bindings.append(payload["binding"])
                self.current = "replacement_ready"
            elif kind in ('not_executed','unknown'):
                require(self.current=='dispatched' and type(payload.get('error')) is str,'failure state drift')
                self.current = kind;self.outcomes[kind] += 1
                if self.replacement_bindings and event["task_id"] == self.replacement_bindings[-1]["task_id"]:
                    self.current = "replacement_stopped"
                if self.run.record["scope"] == API_SMOKE_SCOPE:
                    self.smoke_transport_failure = {k: payload.get(k) for k in
                                                    ("http_status", "body_incomplete", "credential_redacted")}
                if self.responses and kind == 'not_executed':
                    self.last_rejection = payload
                    outcome = "rate_limited" if payload.get("http_status") == 429 else "before_send"
                    if "http_status" in payload and outcome != "rate_limited":
                        outcome = "http_rejected"
                    self.outcomes[outcome] += 1
            elif kind=='received':
                require(self.current=='dispatched' and type(payload.get('body')) is str
                        and type(payload.get('elapsed_seconds')) in (int,float)
                        and math.isfinite(payload['elapsed_seconds']) and payload['elapsed_seconds']>=0,'response state drift')
                self.current = 'received';self.received = payload;self.outcomes['raw_receipts'] += 1
            elif kind=='completed':
                require(self.current=='received' and payload['task_digest']==event['task_id'],'completion without receipt')
                validate_prediction(payload['prediction'],
                                    {'observer': payload['observer'], 'protocol': self.run.protocol})
                if not self.cloud:
                    require(payload['usage']['input_tokens']==self.run.record['budget']['input_token_counts'][len(self.rows)],
                            'actual input tokens differ from native budget')
                require(payload["reply_id"] not in self.reply_ids, "duplicate service reply identity")
                if replay and self.run.tasks is not None:
                    task = self.run.tasks[len(self.rows)]
                    row = _received_prediction(self.run, task, self.received)
                    if self.timed:
                        row["at_unix_ns"] = at
                    require(payload == row, 'completion differs from durable response')
                self.reply_ids.add(payload['reply_id'])
                self.rows.append(payload);self.current = 'pending';self.attempt = 0;self.received = None
            else:
                raise ValueError('unknown journal event')
        self.previous = event['event_digest'];self.sequence += 1

    def append(self, kind, payload):
        if self.timed:
            payload = {**payload, "at_unix_ns": time.time_ns()}
        event = {'sequence':self.sequence,'previous':self.previous,'run_digest':self.run.artifact.manifest_digest,
                 'task_id':self.ids[len(self.rows)],'kind':kind,
                 'attempt':self.attempt+1 if kind=='dispatch' else self.attempt,'payload':payload}
        event['event_digest'] = digest(event)
        # 先验证状态转换，再追加；写失败时整个进程停止，不能继续依赖内存状态。
        self._apply(event)
        raw = canonical_json_bytes(event)+b'\n'
        fd = os.open(self.path,os.O_CREAT|os.O_APPEND|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        try:
            while raw:
                n = os.write(fd,raw)
                require(n>0,'journal write failed')
                raw = raw[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        self.byte_digest.update(raw)
        if self.sequence==1:
            _fsync_directory(self.path.parent)

    def summary(self):
        counts = output_counts((r["prediction"] for r in self.rows), protocol=self.run.protocol)
        summary = {"completed_requests": len(self.rows), "request_count": len(self.ids), **counts,
                "attempts": self.attempts, "transport_outcomes": dict(self.outcomes),
                "state": self.current, "blocked": self.current in ("dispatched", "unknown", "replacement_stopped"),
                "elapsed_seconds": sum(r["elapsed_seconds"] for r in self.rows), "output_directory": str(self.run.root)}
        if self.timed:
            start, end = self.first_dispatch_at_ns, self.last_event_at_ns
            summary.update(first_dispatch_unix_ns=start, last_event_unix_ns=end,
                           wall_seconds=(end - start) / 1e9 if start is not None and end >= start else None,
                           usage_reported_requests=len(self.rows), known_billed_requests=None)
        if self.timed and not self.cloud:
            summary["finish_reasons"] = dict(Counter(row["finish_reason"] for row in self.rows))
        if self.responses:
            costs = [r["provider_response"]["estimated_cost_usd"] for r in self.rows
                     if r["provider_response"]["estimated_cost_usd"] is not None]
            summary.update(logical_requests=self.logical_requests, physical_attempts=self.attempts,
                           physical_dispatches_or_unknown=self.attempts - self.outcomes["before_send"],
                           usage_reported_requests=sum(bool(row["usage"]) for row in self.rows),
                           cost_estimated_requests=len(costs),
                           estimated_cost_usd={tier: str(sum(Decimal(c[tier]) for c in costs))
                                               for tier in costs[0]} if costs else None)
        if self.replacement:
            summary["replacement"] = {**self.replacement, "bindings": self.replacement_bindings}
        return summary



@contextmanager
def run_lock(root):
    path = safe_path(root)
    require((path/'contract').is_dir(),'missing Run contract')
    with safe_path(path/'execution.lock').open('a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def _received_prediction(run, task, receipt):
    return prediction_row(receipt["body"], task, run.spec, run.record["execution"], receipt["elapsed_seconds"],
                          receipt=receipt)


def recover_received(run, journal):
    """离线恢复已经持久化的响应，不启动模型、不发送请求。"""
    require(not journal.summary()['blocked'],'unknown result; no automatic resend')
    if journal.current=='received':
        task = run.tasks[len(journal.rows)]
        received = journal.received
        row = _received_prediction(run, task, received)
        journal.append('completed',row)


def run_model(run, transport, *, resume=False, journal=None, after_received=None, after_completed=None,
              before_dispatch=None, api_smoke_live=False, replacement_digest=None):
    """统一执行；恢复已收到的响应时只重解析，不重新发送。"""
    require(run.tasks is not None,'loaded public tasks required')
    if run.record["scope"] == API_SMOKE_SCOPE:
        live = run.record["mode"] == "live"
        require(callable(before_dispatch) and live == api_smoke_live == isinstance(transport, HttpsTransport),
                "API Smoke real dispatch requires separate authorization")
    journal = journal if journal is not None else Journal(run)
    require(resume or journal.sequence==0,'existing requests require explicit --resume')
    execution_source = run.record["source"]
    if replacement_digest is not None:
        from werewolf.tom_llm.responses_recovery import check_dispatch_window, read_authority, replacement_binding

        require(resume and callable(before_dispatch), "replacement requires explicit resume and a fee/dispatch guard")
        authority = read_authority(run, replacement_digest)
        execution_source = authority["resume_source"]
        require(execution_source == source_identity(), "replacement execution Source changed")
        fee_guard = before_dispatch

        def before_dispatch():
            fee_guard()
            check_dispatch_window(authority)

        require(journal.replacement is None or journal.replacement["authorization_digest"] == replacement_digest,
                "replacement authorization changed")
        if journal.current == "unknown":
            binding = replacement_binding(journal)
            require(journal.replacement is not None or authority["binding"] == binding,
                    "initial replacement journal binding mismatch")
            require(len(journal.replacement_bindings) < authority["max_replacements"],
                    "replacement authorization exhausted")
            before_dispatch()
            journal.append("replacement_authorized", {"authorization_digest": replacement_digest, "binding": binding})
        require(journal.replacement is not None, "replacement continuation requires a bound unknown attempt")
    else:
        require(journal.replacement is None, "replacement continuation requires explicit authorization")
    require(not journal.summary()['blocked'],'unknown result; no automatic resend')
    for task in run.tasks[len(journal.rows):]:
        task_id = run.record['task_digests'][len(journal.rows)]
        if journal.current=='received':
            received = journal.received
        else:
            if replacement_digest is not None:
                require(journal.attempts + len(journal.ids) - len(journal.rows)
                        <= run.record["budget"]["physical_attempt_limit"],
                        "remaining physical attempts cannot cover continuation")
            request = wire(task,run.spec,run.record['execution'])
            dispatch = {'wire_digest':digest(request)}
            if isinstance(run.spec, DeepSeekResponsesSpec):
                dispatch["request_evidence"] = _responses_request_evidence(task, request, run.record["execution"])
            if before_dispatch is not None:
                before_dispatch()
            journal.append('dispatch', dispatch)
            start = time.perf_counter()
            cloud = isinstance(run.spec, CloudSpec)
            try:
                request_id = f"{task_id}-{journal.attempt}" if cloud else task_id
                raw = transport.send(request, request_id)
            except NotExecuted as error:
                evidence = {"error": "DeepSeek request rejected or failed before send"
                            if isinstance(run.spec, DeepSeekResponsesSpec) else str(error)}
                if cloud:
                    evidence.update(getattr(error, "evidence", {}), elapsed_seconds=time.perf_counter() - start)
                journal.append('not_executed', evidence)
                raise
            except Exception as error:
                if cloud:
                    evidence = {"error": "cloud execution outcome unknown", **getattr(error, "evidence", {}),
                                "elapsed_seconds": time.perf_counter() - start}
                else:
                    evidence = {"error": str(error)}
                if not cloud and getattr(error, "response_body", None) is not None:
                    evidence.update(http_status=error.http_status,
                                    response_body_base64=b64encode(error.response_body).decode("ascii"))
                journal.append("unknown", evidence)
                if cloud:
                    raise OutcomeUnknown('execution stopped; unknown result; no resend') from None
                raise OutcomeUnknown('execution stopped; unknown result; no resend') from error
            received = {**(raw if cloud else {"body": raw}), "elapsed_seconds": time.perf_counter() - start}
            journal.append('received',received)
            if after_received:
                after_received(task)
        row = _received_prediction(run, task, received)
        journal.append('completed',row)
        if after_completed:
            after_completed(task)
    if run.record['mode']=='live':
        require(source_identity()==execution_source,'Source changed during Run; cannot seal')
    return seal_run(run,journal)


def seal_run(run, journal):
    require(len(journal.rows)==run.record['request_count'] and journal.current=='pending','incomplete Run')
    persisted = Journal(run)
    require(persisted.previous==journal.previous and persisted.rows==journal.rows,'journal changed during execution')
    rows = journal.rows
    require([r['task_digest'] for r in rows]==run.record['task_digests'],'prediction coverage drift')
    return publish_artifact(run.root/'seal',manifest_fields={'artifact_type':'tom_baseline_predictions',
        'schema_version':run.protocol,'run_digest':run.artifact.manifest_digest,'model':run.key,
        'journal_sha256':sha256_bytes(journal.path.read_bytes()),'rows_digest':digest(rows),
        'summary':journal.summary(),'mode':run.record['mode'], 'scope':run.record['scope']},
        files={'predictions.jsonl':canonical_jsonl_bytes(rows)})


def read_predictions(run, expected=None):
    seal = verify_artifact(run.root/'seal',expected_artifact_type='tom_baseline_predictions',
                           expected_schema_version=run.protocol)
    m = seal.manifest
    require((expected is None or seal.manifest_digest==expected)
            and m['run_digest']==run.artifact.manifest_digest and m['model']==run.key
            and m['mode']==run.record['mode'] and m['scope']==run.record['scope'] and set(m['file_table'])=={'predictions.jsonl'},
            'prediction seal identity drift')
    require(m['journal_sha256']==sha256_bytes(_journal_path(run).read_bytes()),'sealed journal changed')
    journal = Journal(run)
    rows = [strict_json(line) for line in (seal.path/'predictions.jsonl').read_bytes().splitlines()]
    require(digest(rows)==m['rows_digest'] and [r['task_digest'] for r in rows]==run.record['task_digests'],
            'sealed prediction coverage drift')
    require(rows==journal.rows and m['summary']==journal.summary(),'Seal/journal results differ')
    for row,task in zip(rows,run.tasks,strict=True):
        require(all(row[k]==task[k] for k in ROW_FIELDS),
                'prediction scientific row mismatch')
        validate_prediction(row['prediction'], task)
    return seal,rows


def status(run):
    summary = Journal(run).summary()
    return {'run_id':run.record['run_id'],'model':run.key,'mode':run.record['mode'],
            'scope': run.record['scope'], 'seal_present':(run.root/'seal/manifest.json').is_file(),**summary}
