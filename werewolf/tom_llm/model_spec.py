"""固定模型注册表、原生模板、Wire 和真实 CPU Tokenizer 校验。"""

from dataclasses import dataclass, field
from copy import deepcopy
from pathlib import Path

from werewolf.artifact_io import sha256_bytes
from werewolf.tom_llm.common import digest, require, strict_json
from werewolf.tom_llm.prompt import CONDITIONS, SET_PROTOCOL, schema, set_grammar
from werewolf.tom_llm.provider_semantics import CloudSpec, DeepSeekResponsesSpec
from werewolf.tom_llm.task import RAW_LOCAL_MODELS, THINKING_PAIRS, validate_task

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'configs/paper/tom-llm-models-v1.json'
REGISTRY_SHA256 = "2cacfa555cfc4d49aa8fda2ae780d320d5423bca7f654efd0c9e0759551b63af"
BASELINE_MODEL = "qwen35"
LOCAL_MODELS = {**dict.fromkeys(CONDITIONS, BASELINE_MODEL), **RAW_LOCAL_MODELS}
LOCAL_MODELS.update({on: LOCAL_MODELS[off] for on, off in THINKING_PAIRS.items()})
# 已在真实回包中验证的模型原生思考边界。
THINKING_BOUNDARIES = {"qwen35": (248068, 248069), "qwen3": (151667, 151668), "gemma4": (100, 101)}


def registry():
    raw = REGISTRY.read_bytes()
    require(sha256_bytes(raw) == REGISTRY_SHA256, 'model registry identity drift')
    rows = strict_json(raw)
    require(set(rows) == set(LOCAL_MODELS.values()), 'unauthorized model inventory')
    return rows


@dataclass(frozen=True)
class ModelSpec:
    key: str
    _record: dict = field(init=False,repr=False,compare=False)
    _template: bytes | None = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        rows = registry()
        require(self.key in rows, 'unauthorized model identity')
        row = rows[self.key]
        object.__setattr__(self,'_record',row)
        on_disk = self.key == BASELINE_MODEL or row["chat_template"].get("model_directory", False)
        object.__setattr__(self, '_template', None if on_disk else template_bytes(self, row=row))

    def record(self):
        return deepcopy(self._record)

    @property
    def digest(self):
        return digest(self.record())


def template_bytes(spec, *, row=None, model_directory=None, reasoning_parser=None):
    require(type(spec) is ModelSpec, 'explicit ModelSpec required')
    if spec.key == "qwen3" and reasoning_parser == "qwen3":
        # 历史模板固定走关闭思考的分支。开启思考时使用同一权重版本的原生模板。
        path = Path(model_directory) / "tokenizer_config.json"
        require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
                "Qwen3 native tokenizer config missing/symlink")
        raw = path.read_bytes()
        require(sha256_bytes(raw) == spec._record["assets"]["tokenizer_config.json"]["sha256"],
                "Qwen3 native tokenizer config drift")
        return strict_json(raw)["chat_template"].encode("utf-8")
    source = spec._record["chat_template"]
    if spec.key == BASELINE_MODEL or source.get("model_directory", False):
        p = Path(model_directory) / source["path"]
        require(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), "native template missing/symlink")
        raw = p.read_bytes()
        if "json_key" in source:
            native = strict_json(raw)[source["json_key"]]
            require(type(native) is str and native, "invalid embedded native chat template")
            raw = native.encode("utf-8")
        require("sha256" not in source or sha256_bytes(raw) == source["sha256"], "native model template drift")
        return raw
    if row is None:
        return spec._template
    p = Path(__file__).parent / row['chat_template']['path']
    require(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 'model template symlink/missing')
    raw = p.read_bytes()
    require(sha256_bytes(raw) == row['chat_template']['sha256'], 'model template drift')
    return raw


def execution_settings(spec, condition):
    """此轮固定解码与候选预算。生成种子独立封存于 decoding。"""
    if isinstance(spec, CloudSpec):
        require(condition == spec.key, "cloud condition/model mismatch")
        return spec.execution()
    require(LOCAL_MODELS.get(condition) == spec.key, "unknown Baseline condition/model")
    formal_thinking = condition in THINKING_PAIRS
    thinking = formal_thinking or condition in CONDITIONS and CONDITIONS[condition][1]
    row = spec.record()
    kwargs = row["chat_template"]["kwargs"]
    if thinking or spec.key == BASELINE_MODEL:
        kwargs = {**kwargs, "enable_thinking": thinking}
    execution = {"context_length": row["context_length"],
            "decoding": {**row["decoding"], "max_tokens": 2048 if thinking else row["decoding"]["max_tokens"]},
            "chat_template_kwargs": kwargs,
            "reasoning_parser": ("gemma4" if spec.key == "gemma4" else "qwen3") if thinking else None,
            "include_reasoning": thinking,
            "http_timeout_seconds": 120}
    if formal_thinking:
        gemma = spec.key == "gemma4"
        execution["context_length"] = 10240 if gemma else 8192
        execution["decoding"]["max_tokens"] = 4096 if gemma else 1024
        execution["thinking_token_budget"] = None if gemma else 512
        execution["reasoning_boundary_ids"] = list(THINKING_BOUNDARIES[spec.key])
        execution["model_runner"] = "V1" if spec.key == "qwen3" else "auto"
    return execution


def input_limit(execution):
    if "input_token_budget" in execution:
        return execution["input_token_budget"]
    return execution["context_length"] - execution["decoding"]["max_tokens"]


def wire(request, spec, execution):
    if isinstance(spec, CloudSpec):
        validate_task(request, cloud_condition=spec.key)
        require(execution == spec.execution(), "cloud execution settings drift")
        protocol = spec.protocol if isinstance(spec, DeepSeekResponsesSpec) else None
        return spec.request(request["messages"], schema(request["observer"], protocol=protocol), execution)
    validate_task(request)
    require(execution == execution_settings(spec, request["condition"]), "local execution settings drift")
    row = spec.record()
    d = execution["decoding"]
    extra = {"chat_template_kwargs": execution["chat_template_kwargs"],
             "include_reasoning": execution["include_reasoning"], "top_k": d["top_k"], "min_p": d["min_p"]}
    if "reasoning_boundary_ids" in execution:
        extra["return_token_ids"] = True
        if execution["thinking_token_budget"] is not None:
            extra["thinking_token_budget"] = execution["thinking_token_budget"]
    if row["termination"]["extra_stop_token_ids"]:
        extra["stop_token_ids"] = row["termination"]["extra_stop_token_ids"]
    params = {"model": row["model"], "messages": request["messages"], "temperature": d["temperature"],
              "top_p": d["top_p"], "n": d["n"], "max_tokens": d["max_tokens"], "seed": d["seed"],
              "extra_body": extra}
    if request.get("protocol") == SET_PROTOCOL:
        extra["structured_outputs"] = {"grammar": set_grammar(request["observer"])}
    else:
        params["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "bounded_suspicion_weights", "strict": True, "schema": schema(request["observer"])}}
    return params


def verify_cpu_assets(spec, directory):
    """Only locally supplied, exact official small assets; never downloads or loads weights."""
    row = spec.record()
    root = Path(directory)
    require(root.is_dir() and not any(x.is_symlink() for x in (root, *root.parents)), 'CPU asset directory missing/symlink')
    # AutoTokenizer can implicitly consume extra local template/config files. Refuse them.
    audit_only = {'official-api.json', 'snapshot.json', 'LICENSE', 'README.md'}
    require({p.name for p in root.iterdir()} <= set(row['assets']) | audit_only,
            'unbound CPU asset inventory')
    for name, expected in row['assets'].items():
        p = root / name
        require(p.is_file() and not p.is_symlink(), 'CPU asset missing/symlink: ' + name)
        raw = p.read_bytes()
        require(len(raw) == expected['bytes'] and sha256_bytes(raw) == expected['sha256'], 'CPU asset identity drift: ' + name)
    return root


def load_cpu_tokenizer(spec, directory):
    root = verify_cpu_assets(spec, directory)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    expected = spec.record()['tokenizer']
    require(tokenizer.bos_token_id == expected['bos_token_id']
            and tokenizer.eos_token_id == expected['eos_token_id'], 'native special token identity drift')
    return tokenizer


def check_cpu_parity(requests, spec, model_directory, execution):
    """使用已登记模型目录的原生 Tokenizer；不加载权重、不截断上下文。"""
    if spec.key == "ministral":
        from vllm.tokenizers.mistral import MistralTokenizer

        tokenizer = MistralTokenizer.from_pretrained(model_directory, local_files_only=True)
        template = None
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True, trust_remote_code=False)
        template = template_bytes(spec, model_directory=model_directory,
                                  reasoning_parser=execution["reasoning_parser"]).decode("utf-8")
        if spec.key != "qwen3":
            require(tokenizer.get_chat_template() == template, "native CPU and serving chat templates differ")
    kwargs = {"add_generation_prompt": True, **execution["chat_template_kwargs"]}
    limit = input_limit(execution)
    rows = []
    for request in requests:
        messages = request["messages"]
        if template is None:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)
        else:
            text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
            ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
            require(ids == tokenizer.encode(text, add_special_tokens=False), "native template token IDs differ")
            if spec.key == "qwen3":
                # 保留MaKTO仍在使用的封存模板。正式公开请求必须逐条与原生渲染一致。
                serving_ids = tokenizer.apply_chat_template(
                    messages, chat_template=template, tokenize=True, return_dict=False, **kwargs)
                require(serving_ids == ids, "native CPU and serving chat template token IDs differ")
        require(0 < len(ids) <= limit, f"complete PRE exceeds context ({len(ids)} > {limit}); no truncation")
        rows.append((len(ids), digest(ids)))
    return rows
