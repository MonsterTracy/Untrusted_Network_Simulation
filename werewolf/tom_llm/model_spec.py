"""固定模型注册表、原生模板、Wire 和真实 CPU Tokenizer 校验。"""

from dataclasses import dataclass, field
from copy import deepcopy
from pathlib import Path

from werewolf.artifact_io import sha256_bytes
from werewolf.tom_llm.common import digest, require, strict_json
from werewolf.tom_llm.prompt import CONDITIONS, schema
from werewolf.tom_llm.provider_semantics import CloudSpec
from werewolf.tom_llm.task import validate_task

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / 'configs/paper/tom-llm-models-v1.json'
REGISTRY_SHA256 = "e402d656a4f05ac20e0201a2cdef5ae7a65732b70ed9a7d315dfc83852ec6c4b"
BASELINE_MODEL = "qwen35"


def registry():
    raw = REGISTRY.read_bytes()
    require(sha256_bytes(raw) == REGISTRY_SHA256, 'model registry identity drift')
    rows = strict_json(raw)
    require(set(rows) == {'qwen3', 'yi', 'mistral', BASELINE_MODEL}, 'unauthorized model inventory')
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
        object.__setattr__(self, '_template', None if self.key == BASELINE_MODEL else template_bytes(self, row=row))
        object.__setattr__(self,'_record',row)

    def record(self):
        return deepcopy(self._record)

    @property
    def digest(self):
        return digest(self.record())


def template_bytes(spec, *, row=None, model_directory=None):
    require(type(spec) is ModelSpec, 'explicit ModelSpec required')
    if spec.key == BASELINE_MODEL:
        p = Path(model_directory) / spec.record()["chat_template"]["path"]
        require(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), "native template missing/symlink")
        return p.read_bytes()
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
    require(spec.key == BASELINE_MODEL and condition in CONDITIONS, "unknown Baseline condition/model")
    _, thinking = CONDITIONS[condition]
    row = spec.record()
    return {"context_length": row["context_length"],
            "decoding": {**row["decoding"], "max_tokens": 2048 if thinking else row["decoding"]["max_tokens"]},
            "chat_template_kwargs": {**row["chat_template"]["kwargs"], "enable_thinking": thinking},
            "reasoning_parser": "qwen3" if thinking else None, "include_reasoning": thinking,
            "http_timeout_seconds": 120}


def input_limit(execution):
    if "input_token_budget" in execution:
        return execution["input_token_budget"]
    return execution["context_length"] - execution["decoding"]["max_tokens"]


def wire(request, spec, execution):
    if isinstance(spec, CloudSpec):
        validate_task(request, cloud_condition=spec.key)
        require(execution == spec.execution(), "cloud execution settings drift")
        return spec.request(request["messages"], schema(request["observer"]), execution)
    validate_task(request)
    row = spec.record()
    d = execution["decoding"]
    extra = {"chat_template_kwargs": execution["chat_template_kwargs"],
             "include_reasoning": execution["include_reasoning"], "top_k": d["top_k"], "min_p": d["min_p"]}
    return {"model": row["model"], "messages": request["messages"], "temperature": d["temperature"],
            "top_p": d["top_p"], "n": d["n"], "max_tokens": d["max_tokens"], "seed": d["seed"],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "bounded_suspicion_weights", "strict": True, "schema": schema(request["observer"])}},
            "extra_body": extra}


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
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True, trust_remote_code=False)
    template = template_bytes(spec, model_directory=model_directory).decode("utf-8")
    require(tokenizer.get_chat_template() == template, "native CPU and serving chat templates differ")
    kwargs = {"add_generation_prompt": True, **execution["chat_template_kwargs"]}
    limit = input_limit(execution)
    rows = []
    for request in requests:
        text = tokenizer.apply_chat_template(request["messages"], tokenize=False, **kwargs)
        ids = tokenizer.apply_chat_template(request["messages"], tokenize=True, return_dict=False, **kwargs)
        require(ids == tokenizer.encode(text, add_special_tokens=False), "native template token IDs differ")
        require(0 < len(ids) <= limit, f"complete PRE exceeds context ({len(ids)} > {limit}); no truncation")
        rows.append((len(ids), digest(ids)))
    return rows
