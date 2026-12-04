import json
from pathlib import Path

import pytest

from tests.canonical_collection.test_structured_token_plan import _prefix
from werewolf.tom_llm.output import parse_task_output, validate_prediction
from werewolf.tom_llm.prompt import schema
from werewolf.tom_llm.task import public_tasks


def events(task):
    return json.loads(task["messages"][1]["content"].split("公开事件 JSON：\n", 1)[1].split("\n\n", 1)[0])


def test_raw_and_structured_share_only_legal_public_events():
    raw, structured = [list(public_tasks([_prefix()], condition=h))
                       for h in ("raw-non-thinking", "structured-non-thinking")]
    assert [t["observer"] for t in raw] == [0, 1, 3, 4]
    for a, b in zip(raw, structured, strict=True):
        one, two = events(a), events(b)
        assert len(one) == len(two) == 12
        assert one[-1] == two[-1] and one[-1]["event_type"] == "turn_start"
        for r, s in zip(one, two, strict=True):
            if r["event_type"] == "public_speech":
                assert r.pop("content") == _prefix().public_event_history.events[r["event_index"]].raw_text
                assert len(s.pop("content")) == 2
            assert r == s
            assert set(r).isdisjoint({"roles", "q", "private", "actions_after_pre", "suspicion_support"})


def test_structured_retains_speech_with_no_actions():
    from types import SimpleNamespace

    from werewolf.tom_llm.prompt import public_history

    p = _prefix()
    events = json.loads(public_history(p, SimpleNamespace(tokens=()), "structured"))
    assert [row["content"] for row in events if row["event_type"] == "public_speech"] == [[]]


def test_public_task_preparation_opens_no_supervision_or_test_bundle(development, make_run, monkeypatch):
    original = Path.open
    names = set()
    def public_only(file, *args, **kw):
        if file.is_relative_to(development.collection / "games"):
            names.add(file.name)
            game_id, *parts = file.relative_to(development.collection / "games").parts
            assert "/".join(parts) in {"manifest.json", "public/authoritative_pre_prefixes.jsonl"}
            assert game_id in development.validation
        return original(file, *args, **kw)
    monkeypatch.setattr(Path, "open", public_only)
    r = make_run()
    assert len(r.tasks) == r.record["request_count"] and len(names) >= 2


@pytest.mark.parametrize(("first", "status", "error"), [
    ("100", "valid_positive_sum", None),
    ("0", "valid_all_zero", None),
    ("1e-1000", "valid_positive_sum", None),
    ("-1e-1000", "invalid", "out_of_range"),
    ("100.0000000000000000000001", "invalid", "out_of_range"),
    ("true", "invalid", "nonfinite_or_nonnumeric"),
    ('"8"', "invalid", "nonfinite_or_nonnumeric"),
    ("NaN", "invalid", "nonfinite_or_nonnumeric"),
    ("1e999999", "invalid", "out_of_range"),
])
def test_bw100_decimal_boundaries_and_status(first, status, error):
    observer = 3
    seats = schema(observer)["properties"]["weights"]["required"]
    members = ", ".join(f'"{seat}": {weight}' for seat, weight in zip(seats, [first, *["0"]*5], strict=True))
    task = {"observer": observer}
    result = parse_task_output('{"weights": {' + members + '}}', task, finish_reason="stop")
    validate_prediction(result, task)
    assert result["status"] == status and result["failure_type"] == error
    if status == "valid_positive_sum":
        assert result["probability"] == [1., 0., 0., 0., 0., 0., 0.]
    elif status == "valid_all_zero":
        assert result["probability"] == [1/6, 1/6, 1/6, 0., 1/6, 1/6, 1/6]
    else:
        assert result["probability"] is None


@pytest.mark.parametrize(("content", "finish", "error"), [
    ('{"weights":{},"weights":{}}', "stop", "invalid_json"),
    ('{"weights":{"player1":1}}', "stop", "invalid_seats_or_fields"),
    ('{"weights":{},"extra":3}', "stop", "invalid_seats_or_fields"),
    ('{}', "length", "length"),
    ('{}', "tool_calls", "invalid_finish"),
    (None, "stop", "empty_or_refusal"),
])
def test_invalid_content_does_not_become_a_prediction(content, finish, error):
    row = parse_task_output(content, {"observer": 0}, finish_reason=finish)
    assert row == {"status": "invalid", "failure_type": error, "probability": None, "raw_values": None}


def test_shared_prompt_has_no_numeric_example_and_dictionary_only_for_structured():
    raw, thinking, structured = [next(public_tasks([_prefix()], condition=name)) for name in
                                 ("raw-non-thinking", "raw-thinking", "structured-non-thinking")]
    assert raw["messages"] == thinking["messages"] and raw != thinking
    assert "动作词典" not in raw["messages"][0]["content"]
    assert "no_commitment" in structured["messages"][0]["content"]
    for task in (raw, thinking, structured):
        text = "\n".join(m["content"] for m in task["messages"])
        assert "0.166667" not in text and "空报告" in text
        assert all(seat in text for seat in schema(task["observer"])["properties"]["weights"]["required"])


def test_reliability_rates_share_received_denominator():
    from werewolf.tom_llm.output import output_counts

    out = output_counts([{"status": "valid_positive_sum"}, {"status": "valid_all_zero"},
                         {"status": "invalid", "failure_type": "length"}])
    assert out["positive_sum"] + out["all_zero"] + out["invalid"] == out["received"] == 3
    assert out["schema_range_valid_rate"] == out["positive_sum_rate"] + out["all_zero_rate"]
    assert out["schema_range_valid_rate"] + out["other_failure_rate"] == 1
    assert output_counts([])["schema_range_valid_rate"] is None
