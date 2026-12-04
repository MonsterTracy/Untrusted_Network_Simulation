import sys
from types import SimpleNamespace

import pytest

from tests.canonical_collection.test_structured_token_plan import _prefix
from werewolf.tom_llm.model_spec import BASELINE_MODEL, ModelSpec, check_cpu_parity, execution_settings, input_limit, wire
from werewolf.tom_llm.task import public_tasks


@pytest.mark.parametrize("condition", ["raw-non-thinking", "raw-thinking", "structured-non-thinking"])
def test_qwen35_wire_binds_model_template_decoding_and_six_seats(condition):
    model = ModelSpec(BASELINE_MODEL)
    thinking = condition == "raw-thinking"
    execution = execution_settings(model, condition)
    task = next(public_tasks([_prefix()], condition=condition))
    request = wire(task, model, execution)
    row = model.record()
    assert row["revision"] == row["tokenizer_revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert request["model"] == row["model"] and request["messages"] == task["messages"]
    assert {k: request[k] for k in ("temperature", "top_p", "n", "max_tokens", "seed")} == {
        "temperature": 0, "top_p": 1, "n": 1, "max_tokens": 2048 if thinking else 512, "seed": 1729}
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": thinking}, "include_reasoning": thinking, "top_k": -1, "min_p": 0}
    schema = request["response_format"]["json_schema"]["schema"]
    name = schema["required"][0]
    assert name == "weights" and schema["properties"][name]["properties"]["player2"]["maximum"] == 100
    assert schema["properties"][name]["required"] == [f"player{i}" for i in range(2, 8)]


@pytest.mark.parametrize(("thinking", "over"), [(False, False), (False, True), (True, False), (True, True)])
def test_native_token_budget_uses_full_messages_and_fails_without_truncation(tmp_path, monkeypatch, thinking, over):
    template = "native template"
    (tmp_path / "chat_template.jinja").write_text(template)
    model = ModelSpec(BASELINE_MODEL)
    condition = "raw-thinking" if thinking else "raw-non-thinking"
    execution = execution_settings(model, condition)
    count = input_limit(execution) + int(over)
    tasks = list(public_tasks([_prefix()], condition=condition))
    seen = []

    class Tokenizer:
        def get_chat_template(self):
            return template

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking, **options):
            assert add_generation_prompt and enable_thinking is thinking
            assert messages == tasks[len(seen)]["messages"]
            if tokenize:
                assert options == {"return_dict": False}
                seen.append(messages)
                return list(range(count))
            return "complete prompt"

        def encode(self, text, *, add_special_tokens):
            assert text == "complete prompt" and not add_special_tokens
            return list(range(count))

    def local(path, *, local_files_only, trust_remote_code):
        assert path == tmp_path and local_files_only and not trust_remote_code
        return Tokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=local)))
    if over:
        with pytest.raises(ValueError, match="exceeds context"):
            check_cpu_parity(tasks, model, tmp_path, execution)
    else:
        budget = check_cpu_parity(tasks, model, tmp_path, execution)
        assert [n for n, _ in budget] == [count] * len(tasks)
        assert len(seen) == len(budget)


def test_makto_qwen3_registry_and_template_still_available():
    from werewolf.tom_llm.model_spec import template_bytes

    model = ModelSpec("qwen3")
    assert model.record()["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    assert len(template_bytes(model)) > 100
