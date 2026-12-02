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
    raw, structured = [list(public_tasks([_prefix()], history=h, output="probability"))
                       for h in ("raw", "structured")]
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
    r = make_run(history="raw")
    assert len(r.tasks) == r.record["request_count"] and len(names) >= 2


def parse(values, protocol, *, finish="stop"):
    observer = 3
    expected = schema(observer, protocol)
    field = expected["required"][0]
    seats = expected["properties"][field]["required"]
    given = json.dumps({field: dict(zip(seats, values, strict=True))})
    task = {"observer": observer, "output": protocol}
    result = parse_task_output(given, task, finish_reason=finish)
    validate_prediction(result, task)
    return result


@pytest.mark.parametrize(("protocol", "values", "error"), [
    ("probability", [.999, 0, 0, 0, 0, 0], None),
    ("probability", [.99899, 0, 0, 0, 0, 0], "invalid_sum"),
    ("probability", [1.0001, 0, 0, 0, 0, 0], "invalid_probability"),
    ("weight", [1e308, 1e308, 0, 0, 0, 0], None),
    ("weight", [0, 0, 0, 0, 0, 0], "all_zero_weight"),
    ("weight", [-1, 1, 0, 0, 0, 0], "negative_value"),
    ("weight", [True, 1, 0, 0, 0, 0], "nonfinite_or_nonnumeric"),
])
def test_output_protocols_normalize_and_keep_unmodified_valid_numerics(protocol, values, error):
    result = parse(values, protocol)
    assert result["failure_type"] == error
    if error:
        assert result["status"] == "invalid" and result["probability"] is None
    else:
        assert result["raw_values"] == values and sum(result["probability"]) == 1
        assert result["status"] == "valid" and result["probability"][3] == 0


@pytest.mark.parametrize(("content", "finish", "error"), [
    ('{"weights":{},"weights":{}}', "stop", "invalid_json"),
    ('{"weights":{"player1":1}}', "stop", "invalid_seats_or_fields"),
    ('{}', "length", "length"),
    (None, "stop", "empty_or_refusal"),
])
def test_invalid_content_does_not_become_a_prediction(content, finish, error):
    row = parse_task_output(content, {"observer": 0, "output": "weight"}, finish_reason=finish)
    assert row == {"status": "invalid", "failure_type": error, "probability": None, "raw_values": None}
