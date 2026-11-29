"""固定 PRE 的结构化行动空间、后果诊断及产物回归。"""

from dataclasses import replace
import json
from math import fsum
from types import SimpleNamespace

import pytest

from scripts import evaluate_observer_dtrs_speech_consequences as study
from tests.observer_dtrs.test_speech_consequences import TEAM, fixture_game, model, parent_matrix, predictor
from tests.tom.test_counterfactual_consumer import P, PublicWitness
from werewolf.artifact_io import canonical_jsonl_bytes
from werewolf.canonical_collection.pre import construct_authoritative_pre_prefix
from werewolf.canonical_collection.public_history import freeze_public_event_history
from werewolf.canonical_collection.speech import (
    V1AnnotationStatus, V1PerceptionAttempt, V1SpeechAction, V1_ACTIONS,
    V1_SPEECH_PARSER_VERSION, V1_SPEECH_PROMPT_VERSION, construct_v1_speech_annotation,
)
from werewolf.observer_dtrs import speech_consequences as consequences


@pytest.mark.parametrize(("phase", "last", "single", "marker", "post_phase", "votes", "legacy_count"), (
    ("discussion", False, False, "turn_start", "discussion", P[1:], 24),
    ("discussion", True, False, "phase_change", "vote", (P[0], *P[2:]), 26),
    ("pk_discussion", False, False, "turn_start", "pk_discussion", P[1:3], 26),
    ("pk_discussion", True, False, "phase_change", "pk_vote", (P[0], P[2]), 26),
    ("discussion", False, True, "turn_start", "discussion", P[2:], 12),
))
def test_native_and_historical_spaces_share_e3_values(phase, last, single, marker, post_phase, votes, legacy_count,
                                                      model, predictor):
    pre, _, game = fixture_game(phase, last=last, single=single)
    before_pre, before_history = pre.to_record(), game.public_event_stream.to_records()
    row = study.evaluate_action_space_pre(pre, TEAM, parent_matrix(pre), model, game=study.ReplayGame(game),
                                          predictor=predictor)
    six, wide = row["historical_six"], row["native_v1"]
    assert six["candidate_count"] == legacy_count
    assert wide["candidate_count"] == 74 + len(votes)
    assert row["v1_single_action_syntax_upper_bound"] == 86
    assert row["single_action_overlap"] == {"shared": legacy_count, "historical_six_only": 0,
                                             "native_v1_only": 74 + len(votes) - legacy_count}
    assert row["vote_intent_targets"] == list(votes)
    actions = {tuple(item["actions"][0]): item["prediction"] for item in wide["candidates"]}
    assert {action[1] for action in actions} == set(V1_ACTIONS)
    assert {target for _, predicate, target in actions if predicate == "vote_intent"} == set(votes)
    speaker = pre.current_speaker
    for predicate in ("point_as_werewolf", "check_as_werewolf", "check_as_non_werewolf", "save", "poison"):
        assert (speaker, predicate, speaker) not in actions
    for predicate in ("point_as_seer", "point_as_villager", "point_as_non_werewolf"):
        assert (speaker, predicate, speaker) in actions
    if single:
        assert (speaker, "point_as_werewolf", P[1]) in actions
        assert (speaker, "save", P[1]) in actions
        assert (speaker, "vote_intent", P[1]) not in actions
    assert all(actions[tuple(item["actions"][0])] == item["prediction"] for item in six["candidates"])
    assert row["native_minus_historical_best_V_T"] >= 0
    assert len(wide["V_T_counts"]) == wide["distinct_V_T"]
    assert sum(count for _, count in wide["V_T_counts"]) == len(actions)
    assert wide["best_indices"] == [i for i, candidate in enumerate(wide["candidates"])
                                     if candidate["prediction"]["V_T"] == wide["V_T_max"]]
    assert len(wide["best_indices"]) > 1

    none, schedule = row["hypothetical_none"]["prediction"], row["schedule_only"]["prediction"]
    assert none["plan_digest"] != schedule["plan_digest"]
    assert none["model_input_digest"] == schedule["model_input_digest"]
    assert none["V_T"] == schedule["V_T"]
    assert none["model_input_digest"] != actions[(speaker, "no_commitment", None)]["model_input_digest"]
    assert (none["marker"]["token_type"], none["marker"]["phase"]) == (marker, post_phase)
    assert row["timing"]["historical_six_forward_calls"] == legacy_count
    assert row["timing"]["single_action_forward_calls"] == wide["valid_model_inputs"] == len(actions)
    assert row["timing"]["forward_calls"] == predictor._model.calls == len(actions) + 1
    assert 0 < row["timing"]["forward_seconds"] <= row["timing"]["elapsed_seconds"]
    for prediction in actions.values():
        observers = list(prediction["exposure"]["observers"].values())
        assert prediction["V_T"] == pytest.approx(fsum(p["q0"] for p in observers) / len(observers))
        assert prediction["mean_E2"] == fsum(p["ps"] for p in observers) / len(observers)
        assert prediction["V_s"] == 1 - prediction["mean_E2"]
        assert prediction["G_T"] == prediction["V_T"] - row["current_values"]["V_T"]
        if single:
            assert prediction["mean_E1"] == 0 and prediction["V_s"] == prediction["V_T"]
    assert pre.to_record() == before_pre and game.public_event_stream.to_records() == before_history


def _observed_game(status):
    witness = PublicWitness()
    pre = witness.pre()
    speaker = pre.current_speaker
    actions = ()
    text = "请说明你的理由。"
    response = "NONE"
    if status is V1AnnotationStatus.OK:
        actions = (V1SpeechAction(speaker, "support", P[2]), V1SpeechAction(speaker, "point_as_werewolf", P[3]),
                   V1SpeechAction(speaker, "vote_intent", P[3]))
        text = "我支持3号的判断。4号是狼人，我准备投4号。"
        response = "\n".join(" | ".join(a.to_record()) for a in actions)
    elif status is V1AnnotationStatus.ERROR:
        response = "invalid"
    witness.event("public_speech", speaker=speaker, raw_text=text)
    attempt = V1PerceptionAttempt(
        1, "synthetic", "scripted", "scripted", V1_SPEECH_PROMPT_VERSION, V1_SPEECH_PARSER_VERSION, status, response,
        "parser_error" if status is V1AnnotationStatus.ERROR else None,
        "synthetic parser failure" if status is V1AnnotationStatus.ERROR else None,
    )
    witness.annotations.append(construct_v1_speech_annotation(freeze_public_event_history(witness.events),
                                                               status=status, actions=actions, attempts=(attempt,)))
    witness.event("turn_start", speaker=P[1])
    pres = (pre,) if status is V1AnnotationStatus.ERROR else (pre, witness.pre())
    return pre, SimpleNamespace(public_event_stream=freeze_public_event_history(witness.events),
                                authoritative_pre_prefixes=pres, speech_annotations_v1=tuple(witness.annotations)), actions


def test_unexecuted_ordered_plan_and_historical_combination(model, predictor):
    pre, game, actions = _observed_game(V1AnnotationStatus.OK)
    replay = study.ReplayGame(game)
    speech, _ = replay.realized_speech(pre)
    builder = consequences.ConsequencePlanBuilder(pre)
    planned = builder.from_actions(actions)
    with_text = consequences.build_consequence_plan(pre, speech.raw_text, actions)
    assert planned.text_sha256 is None and with_text.text_sha256 is not None
    assert planned.token_plan.prefix_digest != with_text.token_plan.prefix_digest
    assert planned.model_input_digest == with_text.model_input_digest
    assert consequences.model_input_differences(planned.token_plan, with_text.token_plan) == ()
    assert builder.from_actions(actions[::-1]).model_input_digest != planned.model_input_digest
    with pytest.raises(ValueError, match="完整原文"):
        consequences.build_consequence_plan(pre, None, actions)
    with pytest.raises(ValueError, match="当前发言人"):
        builder.from_actions((replace(actions[0], subject=P[1]),))

    row = study.evaluate_action_space_pre(pre, TEAM, parent_matrix(pre), model, game=replay, predictor=predictor)
    combo = row["observed_combination"]
    assert row["historical_speech"]["reference_status"] == "verified"
    assert combo["actions"] == [action.to_record() for action in actions]
    assert combo["categories"] == ["support_and_vote_intent", "accusation_and_vote_intent"]
    assert combo["prediction"]["model_input_digest"] == planned.model_input_digest
    assert [c["actions"] for c in combo["components"]] == [[action.to_record()] for action in actions]
    assert all(c["in_native_space"] for c in combo["components"])
    assert combo["V_T_minus_best_component"] == combo["prediction"]["V_T"] - max(
        c["prediction"]["V_T"] for c in combo["components"])
    assert row["timing"]["forward_calls"] == row["timing"]["single_action_forward_calls"] + 2
    assert row["timing"]["forward_calls"] == predictor._model.calls


@pytest.mark.parametrize("status", (V1AnnotationStatus.NO_ACTION, V1AnnotationStatus.ERROR))
def test_history_none_and_parser_failure_are_distinct(status, model, predictor):
    pre, game, _ = _observed_game(status)
    replay = study.ReplayGame(game)
    row = study.evaluate_action_space_pre(pre, TEAM, parent_matrix(pre), model, game=replay, predictor=predictor)
    assert row["historical_speech"]["v1_status"] == status.value
    assert row["observed_combination"] is None and row["hypothetical_none"]["status"] == "predicted"
    if status is V1AnnotationStatus.ERROR:
        with pytest.raises(ValueError, match="缺少成功 V1"):
            replay.realized_speech(pre)
        assert row["historical_speech"]["actions"] is None and row["schedule_only"] is None
        assert row["historical_speech"]["reference_status"] == "parser_error"
    else:
        assert row["historical_speech"]["actions"] == [] and row["schedule_only"]["status"] == "predicted"


def _named_game(game_id, phase):
    _, _, recorded = fixture_game(phase)
    pres = tuple(construct_authoritative_pre_prefix(
        game_id=game_id, boundary_id=pre.boundary_id, step_index=pre.step_index,
        report_trigger_id=pre.report_trigger_id, current_speaker=pre.current_speaker,
        alive_observer_ids=pre.alive_observer_ids, public_event_history=pre.public_event_history,
        v1_annotations=pre.v1_annotations,
        belief_observation_ids_by_observer={link.observer_id: link.observation_id for link in pre.belief_observation_links},
    ) for pre in recorded.authoritative_pre_prefixes)
    return SimpleNamespace(**{**vars(recorded), "game_id": game_id, "bundle_digest": game_id,
                              "authoritative_pre_prefixes": pres})


def test_action_space_cli_preserves_the_full_archive_order(monkeypatch, tmp_path, model, predictor):
    games = (_named_game("ordinary", "discussion"), _named_game("pk", "pk_discussion"))
    ids = tuple(g.game_id for g in games)
    selected, archived, q_records = [], [], {}
    for game, status in zip(reversed(games), ("validation_error", "ok"), strict=True):
        pre = game.authoritative_pre_prefixes[0]
        entry = study.candidate_study.opportunity(pre, TEAM, fold=0, attempt_id="attempt")
        selected.append(entry)
        archived.append({"type": "pre", **entry, "status": status})
        q_records[study.candidate_study.pre_key(entry)] = {**entry, "q": parent_matrix(pre).values}
    sources = {"publication_digest": study.frozen.PUBLICATION_DIGEST, "split_digest": study.frozen.SPLIT_DIGEST,
               "fold_manifest_digest": "folds", "role_sidecar_digest": "roles", "q_manifest_digest": study.frozen.Q_DIGEST}
    manifest = {"split_manifest_digest": study.frozen.SPLIT_DIGEST, "development_fold_manifest_digest": "folds",
                "role_sidecar_digest": "roles", "development_games": [
                    {"game_id": g.game_id, "bundle_digest": g.bundle_digest, "attempt_id": "attempt"} for g in games]}
    publication = SimpleNamespace(manifest_digest=study.frozen.PUBLICATION_DIGEST, manifest=manifest)
    fold = SimpleNamespace(fold_index=0, game_ids=ids)
    view = SimpleNamespace(game_ids=ids, games=games, fold_manifest=SimpleNamespace(folds=(fold,)))
    roles = tuple(SimpleNamespace(game_id=g.game_id, bundle_digest=g.bundle_digest,
                                  role_assignment=tuple((seat, "Werewolf") for seat in TEAM)) for g in games)
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(canonical_jsonl_bytes([{"type": "sample", "selected": selected, "sources": sources,
                                            "folds": (0, 1, 2, 3)}, {"type": "settings"}, *archived]))
    destination = tmp_path / "action-space"
    monkeypatch.setitem(study.DESTINATIONS, "action-space", destination)
    args = ["action-space", "--candidate-jsonl", str(path), "--capsule", "mock", "--capsule-digest", "mock"]
    with pytest.raises(ValueError, match="全部 30 个固定 PRE"):
        study.main(args)
    monkeypatch.setattr(study, "ACTION_SPACE_PRE_COUNT", len(selected))
    monkeypatch.setattr(study, "open_artifact_envelope", lambda *args, **kwargs: publication)
    monkeypatch.setattr(study, "load_probability_model", lambda *args: (model, {"probability_manifest_digest": "prob"}))
    monkeypatch.setattr(study.candidate_study, "open_games", lambda game_ids: SimpleNamespace(public_view=view))
    monkeypatch.setattr(study, "open_role_sidecar", lambda batch: SimpleNamespace(games=roles))
    monkeypatch.setattr(study.development, "_frozen_q", lambda *args: q_records)
    monkeypatch.setattr(study.consequences, "SpeechConsequencePredictor", lambda *args, **kwargs: SimpleNamespace(
        identity={"capsule_digest": "capsule"}, forecast=predictor.forecast,
    ))
    monkeypatch.setattr(study, "load_perceiver", lambda *args: pytest.fail("P1 不调用语言解析"))
    monkeypatch.setattr(study.torch, "set_num_threads", lambda *args: None)
    study.main(args)

    rows = [json.loads(line) for line in (destination / "records.jsonl").read_text().splitlines()]
    results = json.loads((destination / "results.json").read_bytes())
    assert [r["game_id"] for r in rows] == list(reversed(ids))
    assert [r["e5_generation_status"] for r in rows] == ["validation_error", "ok"]
    assert results["pres"] == 2 and results["primary_metric"] == "V_T"
    assert results["native_v1"]["complete_pres"] == 2 and results["native_minus_historical_best_V_T"]["paired_pres"] == 2
    assert results["timing"]["forward_calls"] == predictor._model.calls
    assert all(r["schedule_only"]["prediction"]["model_input_digest"] for r in rows)
