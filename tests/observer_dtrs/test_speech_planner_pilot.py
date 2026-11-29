"""P2 的固定人口、发送边界、评分及盲审回归。"""

import json
from types import SimpleNamespace

import pytest

from scripts import evaluate_observer_dtrs_speech_consequences as study
from scripts import observer_dtrs_speech_planning as pilot
from tests.observer_dtrs.test_speech_action_space import _named_game
from tests.observer_dtrs.test_speech_consequences import TEAM, fixture_game, model, parent_matrix, predictor
from tests.tom.test_counterfactual_consumer import P
from werewolf.agents.gpt_agent import GPTAgent
from werewolf.artifact_io import canonical_jsonl_bytes, sha256_bytes
from werewolf.backends.openai_compatible import _request_context
from werewolf.observer_dtrs import report_state_decision as decision, report_state_probability as probability
from werewolf.speech.speech_perceiver import SpeechParseAuditResult


RULE = decision.FrozenSharedRule(pilot.THRESHOLDS, "risk", "probability")
TEXTS = ["请说明你的判断依据。", "我反对3号的主张。我准备投4号。", "请说明你的判断依据。"]


def entry_for(i):
    return {"game_id": f"g{i}", "boundary_id": f"b{i}", "prefix_digest": str(i), "attempt_id": "attempt",
            "position": ("discussion_middle", "discussion_last", "pk_nonlast", "pk_last")[i % 4],
            "alive_wolves": i % 2 + 1 if i < 4 else (i % 3) % 2 + 1}


def test_blind_sample_round_robins_without_scores_or_population_order():
    plan = {"sources": {"publication_digest": "pub"}, "selected": [entry_for(i) for i in range(30)]}
    a = pilot.sample_for_review(plan)
    b = pilot.sample_for_review({**plan, "selected": list(reversed(plan["selected"]))})
    assert len(a) == len({r["game_id"] for r in a}) == 6 and a == b
    strata = [("pk_discussion" if r["position"].startswith("pk_") else "discussion", r["alive_wolves"]) for r in a]
    assert strata[:4] == list(pilot.STRATA)
    assert [r["repeat_arm"] for r in a] == ["2wd", "3wd"] * 3
    assert len(plan["selected"]) == 30


@pytest.mark.parametrize("single", [False, True])
def test_sent_cognition_is_projected_per_arm(single, model):
    pre, _, _ = fixture_game(single=single)
    matrix = parent_matrix(pre)
    panel = probability.predict_pre(pre, TEAM, matrix, model)
    contexts = pilot.planner_contexts(pre, TEAM, matrix, model, RULE)
    events = ("speaker_hit",) if single else decision.EVENTS
    base = contexts["context_only"]
    assert "cognition" not in base and len(base["action_semantics"]) == 14
    for arm in pilot.ARMS[1:]:
        assert {k: v for k, v in contexts[arm].items() if k != "cognition"} == base
        assert tuple(contexts[arm]["cognition"]["event_meanings"]) == events
        assert tuple(contexts[arm]["cognition"]["observers"]) == tuple(panel["observers"])
    for seat, row in panel["observers"].items():
        assert contexts["probability"]["cognition"]["observers"][seat]["speaker_hit"] == row["ps"]
        binary = contexts["2wd"]["cognition"]["observers"][seat]
        shared = contexts["3wd"]["cognition"]["observers"][seat]
        assert set(shared) == {"permitted_premises", "unresolved_premises"}
        assert set(binary) == set(shared["permitted_premises"]) | set(shared["unresolved_premises"]) == set(events)
        for event, p in zip(events, (row["ps"], row["pT"])):
            assert binary[event] == ("POS" if p > .5 else "NEG")
            expected = "NEG" if p <= pilot.THRESHOLDS.beta_s else "POS" if p >= pilot.THRESHOLDS.alpha_s else None
            assert shared["permitted_premises"].get(event) == expected
    serialized = json.dumps(contexts, ensure_ascii=False)
    assert '"wolf_suspicion_mass"' not in serialized and '"pT"' not in serialized and '"ps"' not in serialized
    if not single:
        assert "至少一名存活狼人" in contexts["3wd"]["cognition"]["event_meanings"]["team_hit"]


def _agent(seen, *, speeches=TEXTS, omit=(), realization_text=None):
    def chat(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        seen.append(prompt)
        request = json.loads(prompt.rsplit("\n\n", 1)[1])
        properties = kwargs["response_format"]["json_schema"]["schema"]["properties"]
        if "plans" in request:
            assert set(properties) == {"realizations"}
            response = {"realizations": [{"rank": p["rank"], "text": realization_text or speeches[0]}
                                         for p in reversed(request["plans"]) if p["rank"] not in omit]}
        else:
            assert set(properties) == {"speeches"}
            response = {"speeches": speeches}
        _request_context.get().records.append({"elapsed_seconds": .01})
        return json.dumps(response, ensure_ascii=False), {"finish_reason": "stop"}

    return GPTAgent(backend=SimpleNamespace(supports_json_schema=True, chat_with_metadata=chat), model_name="mock")


def _perceiver(speaker=P[0]):
    def parse(**request):
        _request_context.get().records.append({"elapsed_seconds": .01})
        if request["speech"].startswith("无法"):
            return SpeechParseAuditResult([], None, "parser_error", "invalid", "synthetic")
        actions = [[speaker, "oppose", P[2]], [speaker, "vote_intent", P[3]]] if request["speech"] == TEXTS[1] else []
        return SpeechParseAuditResult(actions, "mock", "ok", None, None)

    return SimpleNamespace(parse_with_audit=parse)


def test_shared_cache_none_order_and_failures(model, predictor):
    pre, _, _ = fixture_game()
    matrix = parent_matrix(pre)
    contexts = pilot.planner_contexts(pre, TEAM, matrix, model, RULE)
    plans = [{"rank": 1, "source_index": 0, "expected_v1": [[P[0], "oppose", P[2]]], "P1_V_T": .25},
             {"rank": 2, "source_index": 1, "expected_v1": [[P[0], "vote_intent", P[3]]], "P1_V_T": .1}]
    cache, seen = {}, []
    def run(arm, agent, planned=()):
        return pilot._evaluate_request(pre, TEAM, matrix, model, agent=agent, perceiver=_perceiver(),
                                       predictor=predictor, context=contexts[arm], cache=cache, plans=planned)

    first = run("2wd", _agent(seen))
    other = run("3wd", _agent(seen))
    assert first["timing"]["forward_calls"] == 2 and other["timing"]["forward_calls"] == 0
    assert first["timing"]["parser_calls"] == first["timing"]["parser_backend_attempts"] == 3
    assert first["candidates"][0]["v1_status"] == first["candidates"][2]["v1_status"] == "no_action"
    assert first["candidates"][1]["parse"]["normalized_actions"] == [[P[0], "oppose", P[2]], [P[0], "vote_intent", P[3]]]
    prediction = first["candidates"][1]["prediction"]
    assert prediction["G_T"] == prediction["V_T"] - first["current_values"]["V_T"]
    assert first["selection"]["planner_first_index"] == 0
    assert not pilot.compare_pools(first, other)["pool_V1_differs"]
    failure = run("2wd", _agent(seen, speeches=["无法解析。", TEXTS[1]]))
    assert failure["selection"]["status"] == "incomplete_pool"
    assert failure["selection"]["selected_index"] is None and failure["selection"]["scored_subset_best_indices"] == [1]
    assert failure["selection"]["planner_first_V_T"] is None
    enum = run("context_only", _agent(seen, omit=(1,), realization_text=TEXTS[1]), plans)
    assert enum["candidates"][0]["rank"] == 1 and enum["candidates"][0]["text_status"] == "missing"
    second = enum["candidates"][1]
    assert second["expected_v1"] == plans[1]["expected_v1"] and second["added_actions"] == [[P[0], "oppose", P[2]]]
    assert second["exact_realization"] is False and second["realized_rank"] is None
    assert enum["selection"]["selected_index"] is None
    assert pilot.compare_pools(enum, first, require_all_left=True)["pool_V1_differs"] is None
    assert predictor._model.calls == 2


def test_exact_ties_complete_pool_and_stable_p1_ranking():
    candidates = [{"index": i, "text_status": "valid", "prediction": {"V_T": score}}
                  for i, score in enumerate((.1, .8, .8))]
    result = pilot.compare_selection(candidates)
    assert result["selected_index"] == 1 and result["best_indices"] == [1, 2]
    assert result["top_gap"] == 0 and result["changed_from_first"] is True
    assert pilot.compare_selection(candidates[:1])["top_gap"] is None
    p1 = {"native_v1": {"candidates": [{**c, "actions": [c["index"]]} for c in candidates]}}
    assert [p["source_index"] for p in pilot.highest_native_plans(p1)] == [1, 2, 0]


def test_planner_cli_full_population_and_blind_publication(tmp_path, monkeypatch, predictor):
    frozen = study.frozen
    selected, generated, inputs, p1_rows = [], [], {}, []
    for i in range(30):
        phase = "discussion" if i % 2 else "pk_discussion"
        pre = _named_game(f"game-{i}", phase).authoritative_pre_prefixes[0]
        entry = study.candidate_study.opportunity(pre, TEAM, fold=0, attempt_id="attempt")
        selected.append(entry)
        generated.append({"type": "pre", **entry, "status": "validation_error" if i == 0 else "ok"})
        inputs[pilot.pre_key(entry)] = (pre, TEAM, parent_matrix(pre))
        p1_rows.append({**entry, "e5_generation_status": generated[-1]["status"],
                        "native_v1": {"complete": True, "candidates": [
                            {"actions": [[P[0], "oppose", P[2]]], "prediction": {"V_T": .2}},
                            {"actions": [[P[0], "no_commitment", None]], "prediction": {"V_T": .1}},
                        ]}, "timing": {"single_action_forward_calls": 2}})
    plan = {"type": "sample", "sources": {"publication_digest": frozen.PUBLICATION_DIGEST},
            "folds": [0, 1, 2, 3], "selected": selected}
    archive_path = tmp_path / "candidates.jsonl"
    archive_path.write_bytes(canonical_jsonl_bytes([plan, {"type": "settings"}, *generated]))
    source = {"probability_manifest_digest": RULE.probability_manifest_digest}
    identity = {"capsule_digest": "capsule"}
    p1 = SimpleNamespace(manifest_digest="p1", manifest={
        "mode": "action-space", "candidate_jsonl_sha256": sha256_bytes(archive_path.read_bytes()),
        "probability_source": source, "final_tom": identity,
    })
    publication = SimpleNamespace(manifest_digest=frozen.PUBLICATION_DIGEST,
                                  manifest={"split_manifest_digest": frozen.SPLIT_DIGEST})
    monkeypatch.setattr(study, "open_artifact_envelope", lambda path, **_: p1 if path.name == "p1" else publication)
    monkeypatch.setattr(study, "read_artifact_file", lambda artifact, _: canonical_jsonl_bytes(p1_rows))
    monkeypatch.setattr(study, "load_candidate_inputs", lambda *args: inputs)
    monkeypatch.setattr(study.candidate_study, "bind_q", lambda pre, q: q)
    width = len(probability.FEATURES)
    masked = {"method": probability.MULTINOMIAL, "features": probability.FEATURES,
              "heads": {"state_logits": {"intercept": [0., 0.], "coefficients": [[0., 0.]] * width,
                                         "standardization": {"mean": [0.] * width, "std": [1.] * width}}}}
    monkeypatch.setattr(study, "load_probability_model", lambda *args: (masked, source))
    monkeypatch.setattr(study.report_decision, "load_shared_rule", lambda *args, **kwargs: RULE)
    monkeypatch.setattr(study.consequences, "SpeechConsequencePredictor", lambda *args, **kwargs: SimpleNamespace(
        identity=identity, forecast=predictor.forecast))
    seen = []
    settings = dict.fromkeys(("profile", "backend", "model", "runtime_config_sha256", "temperature", "max_tokens",
                              "max_retries", "chat_template_kwargs", "source_sha256"))
    monkeypatch.setattr(study.candidate_study, "load_agent", lambda _: (_agent(seen), settings))
    monkeypatch.setattr(study, "load_perceiver", lambda _: (_perceiver(), {}))
    monkeypatch.setattr(study.torch, "set_num_threads", lambda *_: None)
    destination = tmp_path / "planner"
    monkeypatch.setitem(study.DESTINATIONS, "planner", destination)
    study.main(["planner", "--capsule", "mock", "--capsule-digest", "mock", "--p1-artifact", str(tmp_path / "p1"),
                "--runtime-config", "mock", "--candidate-jsonl", str(archive_path)])
    rows = [json.loads(line) for line in (destination / "records.jsonl").read_text().splitlines()]
    blind = [json.loads(line) for line in (destination / "blind_review.jsonl").read_text().splitlines()]
    report = json.loads((destination / "results.json").read_text())
    assert len(seen) == 132 and report["planned_pres"] == 30
    assert [pilot.pre_key(r) for r in rows] == [pilot.pre_key(e) for e in selected]
    assert rows[0]["e5_generation_status"] == "validation_error" and len(rows[0]["arms"]) == 4
    assert len(blind) == 6 and report["review_2wd_vs_3wd"]["planned_pres"] == 6
    assert report["pairs"]["2wd/3wd"]["pool_V1_differs"] == {"supported": 30, "different": 0}
    assert "realized_rank" in next(r for r in rows if "enumeration" in r)["enumeration"]["candidates"][0]
    assert all(set(case) == {"review_case", "context", "speeches"} for case in blind)
    assert "known_wolf_team" not in json.dumps(blind) and "prediction" not in json.dumps(blind)
    assert all(set(speech) == {"blind_id", "text", "assessment"} and all(v is None for v in speech["assessment"].values())
               for case in blind for speech in case["speeches"])
    assert sum(p["timing"]["forward_calls"] for p in report["arms"].values()) == predictor._model.calls
