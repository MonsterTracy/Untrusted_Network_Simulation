"""结构化议题、主动作掩码及两臂完整 Mock 游戏。"""

import json
from types import SimpleNamespace

import pytest

from scripts import observer_dtrs_matrix_diagnostic as diagnostic
from tests.observer_dtrs.test_online_speech import (
    AuditedBackend, ConditionedBackend, GPTAgent, ROLES, WerewolfTextEnvV0, _RecordedRuntime,
    _conditioned_policy, _plan, _runtime, _track_native_actions, classic7_full_game_replay_executor,
    model, new_config, pending_runtime, predictor, publish_canonical_game_bundle, snapshot,
)
from tests.tom.test_counterfactual_consumer import P, PublicWitness
from werewolf.agents.llm_agent import BeliefValidationError, matrix_joint_options, parse_matrix_discussion_plans
from werewolf.agents.prompt_template_v0 import (
    DiscussionAct, discussion_actions_for_speaker,
)
from werewolf.canonical_collection.public_history import freeze_public_event_history
from werewolf.canonical_collection.speech import (
    V1AnnotationStatus, V1PerceptionAttempt, V1SpeechAction, V1_SPEECH_PARSER_VERSION, V1_SPEECH_PROMPT_VERSION,
    construct_v1_speech_annotation,
)
from werewolf.observer_dtrs import matrix_planner as matrix
from werewolf.observer_dtrs.speech_runtime import (
    CognitionConditionedSpeechPolicy, SpeechDecisionUnavailable, _conditioned_selection,
)
from werewolf.strategy.counterfactual_tom import derive_public_phase_speaker_order


HEAD = {"intercept": [0.], "coefficients": [[0.]] * 10,
        "standardization": {"mean": [0.] * 10, "std": [1.] * 10}}
TEAM = P[2], P[4]


def speech(witness, speaker, *actions):
    witness.event("turn_start", speaker=speaker)
    witness.event("public_speech", speaker=speaker, raw_text="合成公开议题。")
    normalized = tuple(V1SpeechAction(speaker, action, target) for action, target in actions)
    raw = "\n".join(f"{speaker} | {action} | {target or 'NONE'}" for action, target in actions)
    attempt = V1PerceptionAttempt(1, f"mock-{len(witness.events)}", "mock", "mock",
                                  V1_SPEECH_PROMPT_VERSION, V1_SPEECH_PARSER_VERSION,
                                  V1AnnotationStatus.OK, raw, None, None)
    witness.annotations.append(construct_v1_speech_annotation(
        freeze_public_event_history(witness.events), status=V1AnnotationStatus.OK, actions=normalized, attempts=(attempt,)))


def discussion(prior=(), *, speaker=P[2], alive=P):
    witness = PublicWitness(alive=alive)
    witness.events = witness.events[:3]
    witness.annotations = []
    for seat, actions in prior:
        speech(witness, seat, *actions)
    witness.event("turn_start", speaker=speaker)
    return witness.pre()


def panel_for(pre, team=TEAM, joint=(.3, .25, .25, .2), overrides=None):
    overrides = overrides or {}
    result = {}
    for seat in pre.alive_observer_ids:
        if seat not in team:
            a, b, c, d = overrides.get(seat, joint)
            result[seat] = {"ps": c+d, "pm": b+d, "pT": b+c+d, "joint": (a, b, c, d)}
    return result


def tasks_for(pre, team=TEAM):
    actor = P.index(pre.current_speaker) + 1
    order = derive_public_phase_speaker_order(pre)
    native = discussion_actions_for_speaker(actor, [i for i, seat in enumerate(P, 1) if seat in order and i != actor])
    live = tuple(seat for seat in team if seat in pre.alive_observer_ids)
    observers = tuple(seat for seat in pre.alive_observer_ids if seat not in team)
    return matrix.build_tasks(pre, live, observers, native), native


@pytest.mark.parametrize("cooccurs", [False, True], ids=["case-a-mask", "case-b-basis"])
def test_prior_cases_public_task_invariance_and_masks(cooccurs):
    mate = (("point_as_werewolf", P[4]),)
    other = ("point_as_werewolf", P[5])
    pre = discussion(((P[3], mate + ((other,) if cooccurs else ())),
                      (P[4], (("no_commitment", None),)), (P[5], (("no_commitment", None),)),
                      (P[6], (("no_commitment", None),)), (P[0], (("no_commitment", None),)),
                      (P[1], (("point_as_werewolf", P[2]), other))))
    row = diagnostic.compare(pre, TEAM, panel_for(pre, joint=(.9, .03, .04, .03), overrides={P[1]: (.09, .46, .45, 0.)}))
    assert row["status"] == "ok"
    assert row["difference"]["map_only_task_indices"]
    assert row["difference"]["map_only_activated"] == []
    assert row["difference"]["within_cell"] == ([] if cooccurs else ["Mate-I"])
    assert row["difference"]["map_only_global_main_actions"] == []
    assert row["difference"]["task_basis_only"] is cooccurs
    assert row["arms"]["map-2wd"]["main_actions"]["Mate-I"] == [["point_as_non_werewolf", 5], ["point_as_werewolf", 6]]
    assert ["point_as_werewolf", 6] in row["arms"]["3wd"]["main_actions"]["Self-I"]


def test_unresolved_keeps_public_opening_and_removes_prediction_only_cell():
    pre = discussion(((P[1], (("point_as_werewolf", P[5]),)),))
    row = diagnostic.compare(pre, TEAM, panel_for(pre))
    assert row["all_bnd"] and row["public_supported_when_all_bnd"]
    assert row["arms"]["3wd"]["activated"] == ["Team-V"]
    assert set(row["difference"]["map_only_activated"]) == {"Self-I", "Mate-I"}
    table, native = tasks_for(pre)
    for cell in ("Self-I", "Mate-I"):
        alt = [task for task in table if task.cell == cell]
        assert len(alt) == 2
        assert alt[0].required_premise[-1] == "POS" and alt[1].required_premise[-1] == "NEG"
        assert alt[0].public_basis == alt[1].public_basis
        assert tuple(native[i] for i in alt[0].main_action_indices) == (DiscussionAct("point_as_werewolf", 6),)
        assert alt[0].main_action_indices == alt[1].main_action_indices
    opening = discussion()
    result = diagnostic.compare(opening, TEAM, panel_for(opening))
    assert result["arms"]["3wd"]["activated"] == ["Self-I", "Team-V"]
    assert diagnostic.summarize([row, result])["all_bnd_with_public_support"] == 2
    panel = panel_for(pre)
    del panel[P[1]]
    assert diagnostic.compare(pre, TEAM, panel)["missing_observers"] == [P[1]]


def test_joint_issues_and_capability_claims():
    pre = discussion(((P[6], (("check_as_werewolf", P[2]), ("oppose", P[2]), ("point_as_seer", P[4]))),
                      (P[0], (("support", P[4]),)), (P[1], (("save", P[4]),))))
    table, native = tasks_for(pre)
    public = matrix.main_actions(matrix.active_tasks(table, {}), native)
    assert "Team-I" in public and "Team-R" not in public
    assert DiscussionAct("point_as_non_werewolf", 3) in public["Self-I"]
    assert DiscussionAct("save", 5) not in public["Mate-I"]
    assert DiscussionAct("check_as_werewolf", 3) not in public["Self-I"]
    pre = discussion(((P[6], (("oppose", P[2]), ("support", P[4]))),
                      (P[0], (("support", P[4]),)), (P[1], (("poison", P[4]),))))
    table, _ = tasks_for(pre)
    assert any(task.cell == "Team-R" and task.required_premise is None for task in table)

    witness = PublicWitness()
    witness.events = witness.events[:3]
    witness.annotations = []
    for seat in P:
        speech(witness, seat, ("poison", P[4]) if seat == P[2] else ("no_commitment", None))
    witness.event("phase_change", day=1, phase="vote")
    witness.event("vote_result", votes=[{"voter": seat, "target": P[6] if seat != P[6] else None} for seat in P])
    witness.event("exile_result", exiled_players=[P[6]])
    witness.event("phase_change", day=1, phase="night")
    witness.event("death_announcement", dead_players=[])
    witness.event("phase_change", day=2, phase="discussion")
    witness.alive = P[:-1]
    speech(witness, P[1], ("poison", P[4]))
    witness.event("turn_start", speaker=P[2])
    table, native = tasks_for(witness.pre())
    assert DiscussionAct("poison", 5) in matrix.main_actions(matrix.active_tasks(table, {}), native)["Mate-I"]
    prior, current = (a.event_id for a in witness.annotations if any(act.action == "poison" for act in a.actions))
    matching = [task for task in table if task.cell == "Mate-I" and task.required_premise is None]
    assert any({prior, current} <= {ref[0] for ref in task.public_basis} for task in matching)
    assert not any(ref[1] == "vote" for task in table for ref in task.public_basis)


def test_stale_votes_keep_only_remaining_shared_stances():
    pre = discussion(((P[1], (("vote_intent", P[-1]),)),), alive=P[:-1])
    table, native = tasks_for(pre)
    public = matrix.main_actions(matrix.active_tasks(table, {}), native)
    assert public == {"Team-V": {DiscussionAct("abstain_intent", None), DiscussionAct("no_commitment", None)}}


def test_pk_uses_prior_poll_and_current_intent_with_original_vote_order():
    witness = PublicWitness("pk_discussion")
    del witness.events[-3:]
    witness.annotations.pop()
    speech(witness, P[2], ("vote_intent", P[0]))
    witness.event("turn_start", speaker=P[0])
    pre = witness.pre()
    team = P[:2]
    table, native = tasks_for(pre, team)
    public = matrix.main_actions(matrix.active_tasks(table, {}), native)
    assert public["Self-V"] == {DiscussionAct("vote_intent", 2), DiscussionAct("vote_intent", 3)}
    assert public["Mate-V"] == {DiscussionAct("vote_intent", 3)}
    assert {"action", "vote"} <= {ref[1] for task in table if task.family == "V" for ref in task.public_basis}
    witness.events.pop()  # 将 PK PRE 改为该阶段首位。
    witness.events.pop()
    witness.annotations.pop()
    assert witness.events[-1]["speaker"] == P[2]
    pre = witness.pre()
    table, _ = tasks_for(pre, (P[2], P[5]))
    assert any(task.cell == "Self-I" for task in table)


def test_single_wolf_and_map_tie_and_independence():
    pre = discussion(alive=tuple(p for p in P if p != P[4]))
    table, _ = tasks_for(pre)
    assert {task.cell for task in table} == {"Self-I", "Self-V"}
    assert matrix.permissions({"i": {"ps": .5}}, double=False, arm="map-2wd") == {("i", "Self", "NEG")}
    assert matrix.permissions({"i": {"joint": (.25, .25, .25, .25)}}, double=True, arm="map-2wd") == {
        ("i", o, "NEG") for o in matrix.OBJECTS}
    for a in range(11):
        for b in range(11 - a):
            for c in range(11 - a - b):
                d = 10 - a - b - c
                row = {"joint": (a, b, c, d), "ps": (c+d)/10, "pm": (b+d)/10, "pT": (b+c+d)/10}
                assert matrix.permissions({"i": row}, double=True, arm="3wd") <= matrix.permissions(
                    {"i": row}, double=True, arm="map-2wd")


def _reply(joint_options):
    plans = {}
    for cell, options in joint_options.items():
        vote_cell = cell.endswith("-V")
        position = next((i for i, (_, main) in enumerate(options) if vote_cell and main == 0), 0)
        _, main = options[position]
        plans[cell] = {"joint_index": position}
        if not vote_cell:
            plans[cell].update(aux_rank=1, vote=0)
        elif main != 0:
            plans[cell]["content"] = {"mode": "none"}
    return {"plans": plans, "preferred_index": int(len(plans) > 2)}


def test_semantic_index_masks_and_preferred_contract():
    table, native = tasks_for(discussion())
    tasks = matrix.active_tasks(table, {})
    reply = _reply(matrix_joint_options(tasks))
    decoded, _ = parse_matrix_discussion_plans(json.dumps(reply), candidate_snapshot=native, matrix_tasks=tasks)
    assert len(decoded[0][1]) == 2 and decoded[-1][1:] == ((), 0)
    reply["plans"] = dict(reversed(list(reply["plans"].items())))
    reordered, _ = parse_matrix_discussion_plans(json.dumps(reply), candidate_snapshot=native, matrix_tasks=tasks)
    assert reordered == decoded
    first = reply["plans"][next(iter(tasks))]
    first["aux_rank"] = -1
    with pytest.raises(BeliefValidationError, match="内容计划辅助动作"):
        parse_matrix_discussion_plans(json.dumps(reply), candidate_snapshot=native, matrix_tasks=tasks)
    first["aux_rank"] = 0
    reply["plans"][next(reversed(tasks))]["content"] = [0]
    with pytest.raises(BeliefValidationError, match="投票计划辅助动作"):
        parse_matrix_discussion_plans(json.dumps(reply), candidate_snapshot=native, matrix_tasks=tasks)
    assert _conditioned_selection([.3, .4, .31], 2, optimize=True)["selected_index"] == 1
    no_opt = _conditioned_selection([.3, .4, .31], 2, optimize=False)
    assert no_opt["selected_index"] == 2 and no_opt["top_gap"] == pytest.approx(.09)


class MatrixBackend(ConditionedBackend):
    def chat_with_metadata(self, *, messages, response_format=None, **kwargs):
        if response_format is None:
            return super().chat_with_metadata(messages=messages, response_format=None, **kwargs)
        schema = response_format["json_schema"]
        assert schema["name"] == "matrix_discussion_plans"
        block = messages[-1]["content"].split("\n\nDISCUSSION ACTION SEMANTICS", 1)[0]
        payload = json.loads(block.splitlines()[-1])
        tasks = payload["tasks"]
        assert all(0 <= ref < len(payload["public_evidence"])
                   for options in tasks.values() for _, refs, _ in options for ref in refs)
        plan_schema = schema["schema"]["properties"]["plans"]
        joint = payload["joint_options_by_cell"]
        assert list(joint) == list(tasks) == plan_schema["required"]
        for cell, options in tasks.items():
            assert {index for index, _, _ in options} == {index for index, _ in joint[cell]}
        self.plans.append(tasks)
        result = _reply(joint)
        if self.failure == "planner":
            result["plans"] = {}
        return json.dumps(result), {"finish_reason": "stop"}


def build_matrix_policy(predictor, model, audit, agents, arm, failure=None):
    _, _, rows = _conditioned_policy(predictor, model, audit, agents, arm="3wd")
    backend = MatrixBackend(failure=failure)
    wrapped = AuditedBackend(backend, audit)
    actor = GPTAgent(backend=wrapped, model_name=audit.plan.model_identity)
    def plan(*args, **kwargs):
        return actor.plan_matrix_speech(*args, **kwargs)

    def realize(*args, **kwargs):
        return actor.realize_conditioned_speech(*args, **kwargs)

    for player in agents[:2]:
        player.plan_matrix_speech = plan
        player.realize_conditioned_speech = realize
    policy = CognitionConditionedSpeechPolicy(agents=agents, predictor=predictor, model=model, rule=None,
                                              matrix_head=HEAD, arm=arm, record_evidence=rows.append)
    return policy, wrapped, rows


@pytest.mark.parametrize("arm", matrix.ARMS)
def test_matrix_mock_complete_game(tmp_path, model, predictor, arm):
    plan, claim, setup, agents, audit, recorder, _ = _runtime(plan=_plan(ordered_seed_pool=(1,)))
    env = WerewolfTextEnvV0(random_seed=claim.seed, log_save_path=None, speech_perceiver=setup.speech_perceiver)
    policy, wrapped, rows = build_matrix_policy(predictor, model, audit, agents, arm)
    env.speech_perceiver.backend = wrapped
    native_calls = _track_native_actions(agents)
    replay = classic7_full_game_replay_executor(new_config())
    product = _RecordedRuntime(env, agents, list(ROLES), recorder, audit, replay, online_pilot=policy).run()
    bundle = publish_canonical_game_bundle(tmp_path / recorder.game_id, plan=plan, claim=claim,
                                          evidence=product.evidence, replay_executor=replay)
    assert bundle.manifest["canonical_eligibility"]
    assert len(rows) == len(wrapped._backend.plans) == 7
    assert [call.args[0].boundary_id for call in predictor.predict.call_args_list] == [row["boundary_id"] for row in rows]
    assert native_calls.count("non_wolf_speech") == len(recorder.prefixes) - len(rows)
    assert any(row["selection"]["changed_from_preferred"] for row in rows)
    assert any(len(row["candidates"]) > 2 for row in rows)
    public = {event["event_id"]: event for event in env.public_events}
    assert {(row["phase"], public[row["post_speech"]["boundary_event_id"]]["event_type"]) for row in rows} == {
        ("discussion", "turn_start"), ("discussion", "phase_change"),
        ("pk_discussion", "turn_start"), ("pk_discussion", "phase_change")}
    assert {len(row["cognition"][next(iter(row["cognition"]))]["joint"]) for row in rows} == {4}
    for row in rows:
        chosen = row["candidates"][row["selection"]["selected_index"]]
        assert row["status"] == "committed" and row["method"] == matrix.METHOD and row["arm"] == arm
        assert row["cognition_preferred_index"] == row["selection"]["preferred_index"]
        assert chosen["v1_status"] == "no_action" and chosen["plan_matches_v1"] is False
        assert public[row["commit"]["event_id"]]["raw_text"] == chosen["text"]
        assert row["post_speech"]["reused_selected_prediction"]
        assert chosen["social_prediction"]["V_T"] == max(c["social_prediction"]["V_T"] for c in row["candidates"])
        assert (chosen["social_prediction"]["V_m"] is None) is ("pm" not in next(iter(row["cognition"].values())))


@pytest.mark.parametrize("failure", ["planner", "parser"])
def test_matrix_failure_leaves_pending(model, predictor, failure):
    env, recorder, _ = pending_runtime(native=True)
    agents = [SimpleNamespace() for _ in range(7)]
    policy, wrapped, rows = build_matrix_policy(predictor, model, recorder.call_audit, agents, "3wd", failure)
    env.speech_perceiver.backend = wrapped
    before = snapshot(env, recorder)
    error = BeliefValidationError if failure == "planner" else SpeechDecisionUnavailable
    with pytest.raises(error):
        policy.handle_pre(env=env, recorder=recorder, call_audit=recorder.call_audit,
                          observation=env.get_observation(), handoff=recorder._pending.handoff)
    assert snapshot(env, recorder) == before
    assert len(wrapped._backend.plans) == 1 and rows[0]["status"] == "failed"
    if failure == "parser":
        assert rows[0]["selection"]["status"] == "incomplete_pool"


def test_offline_cli_binds_predictive_panels_and_preserves_unavailable_pre(tmp_path, monkeypatch):
    from scripts import evaluate_observer_dtrs_action_selection as cli
    from werewolf.artifact_io import canonical_jsonl_bytes, publish_artifact
    from werewolf.observer_dtrs import report_state_probability as probability

    dual = discussion()
    single = discussion(((P[1], (("no_commitment", None),)),), alive=tuple(p for p in P if p != P[4]))
    inputs = {(pre.game_id, pre.boundary_id): (pre, TEAM, None) for pre in (dual, single)}
    manifest = {"split_digest": "mock-split"}
    entries = [dict(game_id=pre.game_id, boundary_id=pre.boundary_id, prefix_digest=pre.prefix_digest,
                    step_index=pre.step_index, fold=1, attempt_id="attempt", alive_wolves=count)
               for pre, count in ((dual, 2), (single, 1))]

    def predictions(pre, entry, *, missing=None):
        live = tuple(seat for seat in TEAM if seat in pre.alive_observer_ids)
        for seat in pre.alive_observer_ids:
            if seat in TEAM or seat == missing:
                continue
            base = {"q0": .4, "q1": .0 if len(live) == 1 else .25, "q2": .6 if len(live) == 1 else .35,
                    "ps": .6 if len(live) == 1 else .35, "pT": .6}
            values = (base if len(live) == 1 else {"e1": base, "methods": {"tom_conditioned": {
                "pm": .4, "E00": .4, "E01": .25, "E10": .2, "E11": .15}}})
            yield {**entry, **values, "acting_wolf": pre.current_speaker, "observer_id": seat, "alive_wolf_ids": live}

    def seal(name, kind, records):
        return publish_artifact(tmp_path / name, manifest_fields={
            "artifact_type": kind, "schema_version": kind, "artifact_identity": name,
        }, files={"oof_predictions.jsonl": canonical_jsonl_bytes(records)})

    e1 = seal("probability", probability.ARTIFACT_TYPE, predictions(single, entries[1], missing=P[1]))
    teammate = seal("teammate", matrix.TEAMMATE_TYPE, predictions(dual, entries[0]))
    monkeypatch.setattr(cli.probability_study, "E1_MANIFEST_DIGEST", e1.manifest_digest)
    monkeypatch.setattr(cli.replay.frozen, "DATA", tmp_path)
    monkeypatch.setattr(cli, "_frozen_publication", lambda: manifest)
    monkeypatch.setattr(matrix, "frozen_inputs", lambda *args, **kwargs: (teammate, HEAD))
    monkeypatch.setattr(cli.replay, "read_candidate_study", lambda _: ({"sources": manifest, "selected": entries}, None, None, "cohort"))
    monkeypatch.setattr(cli.replay, "load_candidate_inputs", lambda *_: inputs)

    cli.main(["diagnose-matrix", "--candidate-jsonl", str(tmp_path / "cohort.jsonl"),
              "--probability-artifact", str(tmp_path / "probability")])
    dest = tmp_path / "dtrs/speech-matrix-mechanism"
    results = json.loads((dest / "results.json").read_text())
    rows = [json.loads(line) for line in (dest / "records.jsonl").read_text().splitlines()]
    assert results["status_counts"] == {"ok": 1, "unavailable": 1}
    assert results["e1_manifest_digest"] == e1.manifest_digest
    assert len(rows[0]["observers"]) == 5 and rows[0]["all_bnd"]
    assert rows[1]["missing_observers"] == [P[1]] and P[1] in rows[1]["observers"]


@pytest.mark.parametrize("count", [1, 2, 3, 6, 7])
def test_joint_options_preserve_all_original_task_actions_and_native_auxiliary(count):
    from werewolf.agents.prompt_template_v0 import compile_discussion_intent, project_discussion_content_indices

    native = discussion_actions_for_speaker(3, [1, 2, 4, 5, 6, 7])
    active = {}
    for cell in matrix.CELLS[:count]:
        obj, family = cell.split("-")
        if family == "V":
            indices = (0, 2)
        else:
            predicates = matrix.IDENTITY if family == "I" else matrix.RELATION
            indices = tuple(i for i, act in enumerate(native) if act.action in predicates)[:2]
        active[cell] = {
            1: matrix.MatrixTask(obj, family, (("public", "action", 0),), None, indices),
            8: matrix.MatrixTask(obj, family, (("other", "action", 1),), ("player2", obj, "POS"), (indices[-1],)),
        }
    options = matrix_joint_options(active)
    for slot, (cell, choices) in enumerate(options.items()):
        assert choices == tuple((task_id, main) for task_id, task in active[cell].items()
                                for main in task.main_action_indices)
        for joint, (task_id, main) in enumerate(choices):
            reply = _reply(options)
            auxiliary = (3, 4) if cell.endswith("-V") and main else () if main == 0 else (3,)
            vote = 0 if cell.endswith("-V") else 1
            plan = reply["plans"][cell] = {"joint_index": joint}
            if cell.endswith("-V"):
                if main:
                    remaining = [i for i in project_discussion_content_indices(native) if i != auxiliary[0]]
                    plan["content"] = {"mode": "two", "first_index": auxiliary[0],
                                       "second_rank": remaining.index(auxiliary[1])}
            else:
                available = [index for index in project_discussion_content_indices(native) if index != main]
                plan.update(aux_rank=available.index(auxiliary[0]) + 1 if auxiliary else 0, vote=vote)
            reply["preferred_index"] = count - 1
            decoded, preferred = parse_matrix_discussion_plans(
                json.dumps(reply), candidate_snapshot=native, matrix_tasks=active)
            content, stance = (auxiliary, main) if cell.endswith("-V") else ((main, *auxiliary), vote)
            assert decoded[slot] == (task_id, content, stance) and preferred == count - 1
            compiled = compile_discussion_intent(native, public_content_action_indices=content, public_vote_stance_index=stance)
            if cell.endswith("-V") and main == 0:
                assert compiled == (DiscussionAct("no_commitment", None),)

        reply["plans"][cell]["joint_index"] = len(choices)
        with pytest.raises(BeliefValidationError, match="联合索引"):
            parse_matrix_discussion_plans(json.dumps(reply), candidate_snapshot=native, matrix_tasks=active)


def test_mate_identity_auxiliary_ranks_cover_every_non_primary_native_index():
    from werewolf.agents.llm_agent import day_cognition_response_format

    native = (DiscussionAct("point_as_werewolf", 1), DiscussionAct("vote_intent", 3),
              DiscussionAct("point_as_villager", 2), DiscussionAct("support", 4))
    active = {"Mate-I": {4: matrix.MatrixTask("Mate", "I", (), None, (0, 2))}}
    schema = day_cognition_response_format(supports_json_schema=True, candidate_snapshot=native,
                                           claim_ids=(), matrix_tasks=active)["json_schema"]["schema"]
    fields = schema["properties"]["plans"]["properties"]["Mate-I"]["properties"]
    for joint, main in enumerate((0, 2)):
        for rank, auxiliary in zip(fields["aux_rank"]["enum"], [None, *[i for i in (0, 2, 3) if i != main]], strict=True):
            for vote in fields["vote"]["enum"]:
                reply = {"plans": {"Mate-I": {"joint_index": joint, "aux_rank": rank, "vote": vote}}, "preferred_index": 0}
                decoded, preferred = parse_matrix_discussion_plans(
                    json.dumps(reply), candidate_snapshot=native, matrix_tasks=active)
                assert decoded == ((4, (main,) if auxiliary is None else (main, auxiliary), vote),)
                assert preferred == 0


@pytest.mark.parametrize(("cell", "joint", "stance", "repeated"), [
    ("Self-V", 0, 3, 7), ("Team-V", 1, 1, 41), ("Self-V", 1, 1, 0),
    ("Team-V", 1, 3, 44), ("Team-V", 1, 1, 12), ("Mate-V", 0, 4, 47),
    ("Team-V", 5, 5, 31), ("Self-V", 1, 1, 12), ("Mate-V", 1, 4, 45),
    ("Team-V", 0, 6, 0),
])
def test_archived_duplicate_vote_auxiliary_fields_are_rejected(cell, joint, stance, repeated):
    # 封存失败响应中触发拒绝的原样字段。其他格与问题无关。
    from werewolf.agents.llm_agent import MatrixAuxiliaryValidationError

    native = discussion_actions_for_speaker(3, [1, 2, 4, 5, 6, 7])
    obj, _ = cell.split("-")
    tasks = {cell: {j: matrix.MatrixTask(obj, "V", (), None, (stance,)) for j in range(joint + 1)}}
    response = {"plans": {cell: {"joint_index": joint, "content": [repeated, repeated]}}, "preferred_index": 0}
    with pytest.raises(MatrixAuxiliaryValidationError, match="投票计划辅助动作"):
        parse_matrix_discussion_plans(json.dumps(response), candidate_snapshot=native, matrix_tasks=tasks)


@pytest.mark.parametrize("n", [0, 1, 2, 5])
def test_vote_schema_covers_exact_ordered_auxiliary_space(n):
    from itertools import permutations
    from werewolf.agents.llm_agent import day_cognition_response_format

    native = (DiscussionAct("vote_intent", 7), *(DiscussionAct("support", j + 1) for j in range(n)))
    tasks = {"Team-V": {0: matrix.MatrixTask("Team", "V", (), None, (1,))}}
    response = day_cognition_response_format(supports_json_schema=True, candidate_snapshot=native,
                                             claim_ids=(), matrix_tasks=tasks)
    schema = response["json_schema"]["schema"]["properties"]["plans"]["properties"]["Team-V"]
    variants = schema["properties"]["content"]["oneOf"]
    decoded = []
    for variant in variants:
        choices = {"mode": ["none"]} | {key: spec["enum"] for key, spec in variant["properties"].items()}
        from itertools import product
        for values in product(*choices.values()):
            value = {"joint_index": 0, "content": dict(zip(choices, values, strict=True))}
            data = {"plans": {"Team-V": value}, "preferred_index": 0}
            (plan,), _ = parse_matrix_discussion_plans(json.dumps(data), candidate_snapshot=native, matrix_tasks=tasks)
            assert plan[2] == 1
            decoded.append(plan[1])
    assert len(decoded) == 1 + n*n
    assert set(decoded) == {(), *[(i,) for i in range(1, n+1)], *permutations(range(1, n+1), 2)}


def test_v1_preserves_authoritative_speaker_and_does_not_repair_subject():
    from werewolf.speech.speech_perceiver import SpeechActionValidationError, SpeechPerceiver

    with pytest.raises(SpeechActionValidationError, match="current speaker"):
        SpeechPerceiver._normalize([["player7", "point_as_werewolf", "player4"]], speaker=4)
    actual = [["player4", "point_as_werewolf", "player4"]]
    assert SpeechPerceiver._normalize(actual, speaker=4) == actual


def _m3_plan(text, *, orientation="R_ZERO", premises=(), focus=()):
    return {"orientation": orientation, "declared_premises": list(premises), "bnd_focus": list(focus),
            "strategy_goal": {"objective": "核对公开证据", "focus_players": [],
                              "cognitive_link": "延续公开讨论", "planned_approach": "逐项核对"},
            "evidence_refs": [], "public_speech_text": text}


def test_m3_dynamic_schema_does_not_grant_pool_completeness():
    active = ("R_ZERO", "R_POS")
    with_one = matrix.m3_response_format(("R_ZERO",), direct={}, event_ids=(), wolf_count=1)
    with_two = matrix.m3_response_format(active, direct={"P2:S": "POS"}, event_ids=(), wolf_count=1)
    for orientations, schema in ((["R_ZERO"], with_one), (list(active), with_two)):
        properties = schema["json_schema"]["schema"]["properties"]["candidates"]["items"]["properties"]
        assert properties["orientation"]["enum"] == orientations
        assert list(properties) == ["orientation", "declared_premises", "bnd_focus", "strategy_goal",
                                    "evidence_refs", "public_speech_text"]
    plans = [_m3_plan(f"核对公开发言 {i}。") for i in range(3)]
    parsed = matrix.m3_parse_pool(json.dumps({"candidates": plans}), with_two)
    slots = [{"plan": plan, "text": plan["public_speech_text"], "f1": [], "count": {},
              "social_prediction": {"model_input_digest": "same"}} for plan in parsed]
    pool = matrix.m3_pool_status(slots, active, False, protocol_ok=True)
    assert pool["pool_state"] == "partial_contract_pool"
    assert pool["flags"]["budget_complete"] and not pool["flags"]["orientation_coverage_complete"]
    with pytest.raises(ValueError):
        matrix.m3_parse_pool(json.dumps({"candidates": [_m3_plan("正文", orientation="R_NEG")]}), with_two)


@pytest.mark.parametrize(("wolf_count", "regions", "wanted"), [
    (1, {"player2": ("NEG",)}, ("R_NEG",)),
    (1, {"player2": ("POS",)}, ("R_POS",)),
    (2, {"player2": ("POS", "NEG", "POS")}, ("R_POS", "R_NEG")),
])
def test_m3_binary_does_not_activate_zero(wolf_count, regions, wanted):
    assert matrix.m3_permissions(regions, wolf_count, arm="m3-no3wd")[0] == wanted
    assert matrix.m3_permissions(regions, wolf_count, arm="full-m3")[0] == ("R_ZERO", *wanted)


def test_m3_schema_binds_current_premises_focus_and_evidence():
    direct = {"P2:S": "POS", "P2:M": "NEG", "P2:T": "POS", "P3:S": "BND"}
    events = {"event-000005", "event-000001"}
    schema = matrix.m3_response_format(("R_ZERO", "R_POS", "R_NEG"), direct=direct, event_ids=events, wolf_count=2)
    fields = schema["json_schema"]["schema"]["properties"]["candidates"]["items"]["properties"]
    assert fields["declared_premises"]["items"]["enum"] == ["P2:M", "P2:S", "P2:T"]
    assert fields["bnd_focus"]["items"]["enum"] == ["P3:S"]
    assert fields["evidence_refs"]["items"]["enum"] == [
        "event-000001", "event-000005", "private:wolf_identity", "private:living_mate"]
    candidate = _m3_plan("我会核对公开发言。", orientation="R_POS", premises=("P2:S",), focus=("P3:S",))
    candidate["evidence_refs"] = ["event-000005"]
    assert matrix.m3_parse_pool(json.dumps({"candidates": [candidate]}), schema) == [candidate]
    for field, invalid in (("declared_premises", "P3:S"), ("bnd_focus", "P2:T"), ("evidence_refs", "event-000006")):
        with pytest.raises(ValueError):
            matrix.m3_parse_pool(json.dumps({"candidates": [{**candidate, field: [invalid]}]}), schema)
    # 枚举通过也不能替代候选的重复引用与方向前提核验。
    invalid = {**candidate, "declared_premises": ["P2:M", "P2:M"]}
    assert matrix.m3_parse_pool(json.dumps({"candidates": [invalid]}), schema) == [invalid]
    errors, _ = matrix.m3_candidate_rejections(invalid, direct, events, 2)
    assert errors == ["duplicate_references", "required_orientation_premise_absent"]


@pytest.mark.parametrize(("active", "direct", "empty_field"), [
    (("R_ZERO",), {"P2:S": "BND"}, "declared_premises"),
    (("R_NEG",), {"P2:S": "NEG"}, "bnd_focus"),
])
def test_m3_schema_forces_empty_array_when_no_references(active, direct, empty_field):
    schema = matrix.m3_response_format(active, direct=direct, event_ids=(), wolf_count=1)
    fields = schema["json_schema"]["schema"]["properties"]["candidates"]["items"]["properties"]
    assert fields[empty_field] == {"type": "array", "items": {"type": "string"}, "maxItems": 0}
    assert fields["evidence_refs"]["items"]["enum"] == ["private:wolf_identity"]
    candidate = _m3_plan("核对公开讨论。", orientation=active[0])
    assert matrix.m3_parse_pool(json.dumps({"candidates": [candidate]}), schema) == [candidate]
    with pytest.raises(ValueError):
        matrix.m3_parse_pool(json.dumps({"candidates": [{**candidate, empty_field: ["P2:S"]}]}), schema)


def test_m3_formal_population_requires_explicit_parent_order_or_seed_range():
    from scripts.evaluate_observer_dtrs_action_selection import _m3_formal_population
    from scripts.run_werewolf_baseline import _scenarios

    parent = _scenarios("local_qwen")
    by_order = _m3_formal_population(parent, "parent-order")
    assert [row["parent_ordinal"] for row in by_order] == list(range(100))
    assert by_order[-1]["seed"] == 10154
    by_seed = _m3_formal_population(parent, "seed-range")
    assert [row["seed"] for row in by_seed] == list(range(10000, 10100))
    assert by_seed[-1]["parent_ordinal"] == 198
    with pytest.raises(ValueError):
        _m3_formal_population(parent, None)


def test_m3_formal_bootstrap_keeps_failed_pairs_in_itt():
    from scripts.observer_dtrs_gameplay_report import _paired_win_differences

    groups = {
        arm: [{"scenario_id": str(i), "winner": win} for i, win in enumerate(winners)]
        for arm, winners in (("native", ("Villager", "Werewolf")), ("m3-no3wd", (None, "Villager")),
                             ("full-m3", ("Werewolf", "Werewolf")))
    }
    estimates = _paired_win_differences(groups)
    assert estimates["C-B"]["ITT"] == {"pairs": 2, "difference": 1.0, "ci95": [1.0, 1.0]}
    assert estimates["B-A"]["ITT"]["pairs"] == 2
    assert estimates["B-A"]["both_completed"] == {"pairs": 1, "difference": -1.0, "ci95": [-1.0, -1.0]}


def test_m3_binary_uses_marginal_half_and_step4_thresholds():
    from pathlib import Path

    from werewolf.observer_dtrs.report_state_decision import m3_report_regions

    single = {"player1": {"ps": 0.5}, "player2": {"ps": 0.49}}
    assert m3_report_regions(single, wolf_count=1, point=None) == {"player1": ("POS",), "player2": ("NEG",)}
    panel = {"player1": {"ps": 0.49, "pm": 0.49, "pT": 0.90},
             "player2": {"ps": 0.49, "pm": 0.5, "pT": 0.60}}
    assert m3_report_regions(panel, wolf_count=2, point=None) == {
        "player1": ("NEG", "NEG", "NEG"), "player2": ("NEG", "POS", "POS")}
    path = Path(__file__).resolve().parents[2] / "data/threshold_selection_manifest"
    if not path.is_dir():
        pytest.skip("此工作区没有本地冻结 Step 4 Artifact")
    dual, one = matrix.epoch35_thresholds(path, expected_digest=matrix.M3_RISK_DIGEST, e1_digest=matrix.M3_E1_DIGEST,
                                         teammate_digest=matrix.M3_MATE_DIGEST, capsule_digest=matrix.M3_CAPSULE_DIGEST)
    assert (dual.beta, dual.alpha) == (0.14931729313825481, 0.8690688206332151)
    assert (one.beta, one.alpha, one.neg_enabled) == (None, 0.5393061949893523, False)
    assert m3_report_regions(single, wolf_count=1, point=one) == {"player1": ("BND",), "player2": ("BND",)}


@pytest.mark.parametrize(("text", "match"), [
    ("先查 BND。", ("BND",)), ("先查 bnd。", ("bnd",)), ("这里是 R_POS。", ("R_POS",)),
    ("这里是 r_pos。", ("r_pos",)), ("我会核实 P3:M。", ("P3:M",)), ("我会核实 p3:m。", ("p3:m",)),
    ("我是狼人。", ()), ("我不是狼人。", ()), ("存活概率。", ()), ("狼队内部。", ()),
])
def test_m3_precise_speech_rejection(text, match):
    errors, matches = matrix.m3_candidate_rejections(_m3_plan(text), {}, set(), 1)
    assert matches == match
    assert ("internal_protocol_symbol" in errors) == bool(match)


def test_m3_p7_public_seat_and_first_person_binding():
    from werewolf.agents.prompt_template_v0 import m3_speech_messages
    from werewolf.speech.speech_perceiver import SpeechPerceiver

    pre = discussion(speaker="player7", alive=tuple(p for p in P if p != "player5"))
    cognition = {seat: ("NEG",) for seat in pre.alive_observer_ids if seat != "player7"}
    active, direct = matrix.m3_permissions(cognition, 1, arm="m3-no3wd")
    messages = m3_speech_messages(pre, team=("player5", "player7"), cognition=cognition,
                                  active=active, neg_enabled=True)
    assert "当前发言：P7" in messages[1]["content"]
    assert "自己为狼人（P7）" in messages[1]["content"] and "Self={P7}" in messages[1]["content"]
    assert "private:living_mate" not in messages[1]["content"] and "NEG 已关闭" not in messages[1]["content"]
    assert "ACTIVE：R_NEG" in messages[1]["content"]
    assert "采用 R_ZERO-public" not in messages[0]["content"]
    assert "公开发言正文必须为纯自然语言，严禁出现 BND、R_POS、R_NEG、R_ZERO 或 P2:S 等内部代码。" in messages[0]["content"]
    speech_text = "我 P7 是狼人。"
    assert matrix.m3_candidate_rejections(_m3_plan(speech_text), direct, set(), 1) == ([], ())
    v1 = SpeechPerceiver()
    prompt = v1._build_prompt(7, speech_text, pre.public_temporal_state.day, "speech")
    assert "当前发言者：player7" in prompt and speech_text in prompt
    parsed = v1._extract_response_actions("player7 | point_as_werewolf | player7")
    assert v1._normalize(parsed=parsed, speaker=7) == [["player7", "point_as_werewolf", "player7"]]


@pytest.mark.parametrize("case", ["committed", "all_f1", "post_gap", "unknown_commit", "event_mismatch", "asset_mismatch"])
def test_m3_filters_before_v1_and_commits_exact_original(predictor, model, case, monkeypatch):
    from unittest.mock import Mock
    from tests.observer_dtrs.test_speech_candidates import frozen_q
    from werewolf.observer_dtrs import speech_runtime
    from werewolf.observer_dtrs.speech_consequences import PostSpeechAuditUnavailable
    from werewolf.observer_dtrs.speech_runtime import M3SpeechPolicy, SpeechDecisionUnavailable

    raw = "  先核对原话，我不是狼人。\n  "
    env, recorder, _ = pending_runtime(native=True)
    calls, records = [], []
    pre = recorder._pending.prefix
    predictor._identity_bytes = b'{"fixture":true}'
    predictor.predict = Mock(side_effect=lambda current: SimpleNamespace(
        game_id=current.game_id, boundary_id=current.boundary_id, prefix_digest=current.prefix_digest,
        probabilities=frozen_q(current).values))
    predictor.forecast = Mock(wraps=predictor.forecast)
    native_commit = speech_runtime.commit_public_speech

    if case == "post_gap":
        predictor.observe_after_speech = Mock(side_effect=PostSpeechAuditUnavailable("no audit vector"))
    elif case == "unknown_commit":
        monkeypatch.setattr(speech_runtime, "commit_public_speech", Mock(return_value=None))
    elif case in ("event_mismatch", "asset_mismatch"):
        def conflicting_commit(*args, **kwargs):
            result = native_commit(*args, **kwargs)
            if case == "event_mismatch":
                event = next(event for event in reversed(env.public_events) if event["event_type"] == "public_speech")
                event["raw_text"] = "实际保留的冲突发言"
            else:
                predictor._identity_bytes = b'{"fixture":false}'
            return result

        monkeypatch.setattr(speech_runtime, "commit_public_speech", conflicting_commit)

    class M3Backend:
        supports_json_schema = True

        def chat_with_metadata(self, *, messages, response_format=None, **kwargs):
            if response_format is not None:
                calls.append("planning")
                assert f"当前发言：P{env.current_act_idx + 1}" in messages[1]["content"]
                fields = response_format["json_schema"]["schema"]["properties"]["candidates"]["items"]["properties"]
                orientations = fields["orientation"]["enum"]
                assert "R_ZERO" not in orientations and fields["bnd_focus"]["maxItems"] == 0
                orientation = orientations[0]
                sign = "+" if orientation == "R_POS" else "-"
                permits = next(line for line in messages[1]["content"].splitlines() if line.startswith(f"PERMIT{sign}："))
                premise = permits.split("：", 1)[1].split(",")[0]
                assert premise in fields["declared_premises"]["items"]["enum"]
                plans = [_m3_plan(text, orientation=orientation, premises=(premise,)) for text in (
                    "内部方向 R_POS。" if case == "all_f1" else raw, "不能把 P3:M 当成事实。", "内部方向 BND。")]
                return json.dumps({"candidates": plans}), {"finish_reason": "stop"}
            calls.append("v1")
            assert raw in messages[0]["content"]
            assert "P3:M" not in messages[0]["content"] and "内部方向 BND" not in messages[0]["content"]
            return "NONE", {"finish_reason": "stop"}

    wrapped = AuditedBackend(M3Backend(), recorder.call_audit)
    env.speech_perceiver.backend = wrapped
    agent = GPTAgent(backend=wrapped, model_name=recorder.call_audit.plan.model_identity)
    policy = M3SpeechPolicy(agents=[agent] * 7, predictor=predictor, model=model, mate_head=HEAD,
                            thresholds=None, arm="m3-no3wd", record_evidence=records.append)
    args = dict(env=env, recorder=recorder, call_audit=recorder.call_audit,
                observation=env.get_observation(), handoff=recorder._pending.handoff)
    if case == "all_f1":
        actions_before = tuple(recorder.submitted_gameplay_actions)
        with pytest.raises(SpeechDecisionUnavailable, match="F2:no_admitted_candidates"):
            policy.handle_pre(**args)
        assert calls == ["planning"] and predictor.forecast.call_count == 0
        assert tuple(recorder.submitted_gameplay_actions) == actions_before
        record, = records
        assert record["pool"]["pool_state"] == "method_failed"
        assert record["commit_status"] == "not_committed" and record["failure"] == "F2-A"
        return
    if case in ("unknown_commit", "event_mismatch", "asset_mismatch"):
        with pytest.raises(SpeechDecisionUnavailable, match="F2:"):
            policy.handle_pre(**args)
        record, = records
        assert record["method_status"] == "method_failed" and record["game_status"] == "game_aborted_by_method_failure"
        assert record["commit_status"] == ("committed" if case == "asset_mismatch" else "unconfirmed")
        assert record["post_speech_audit_status"] == "not_attempted"
        assert bool(record["commit_observed"]["event_ids"]) == (case != "unknown_commit")
        return
    policy.handle_pre(**args)
    assert calls == ["planning", "v1"] and predictor.forecast.call_count == 1
    record, = records
    assert record["pool"]["pool_state"] == "partial_contract_pool"
    assert record["selection"]["tie_representative_id"] == record["candidates"][0]["candidate_id"]
    assert record["commit"]["u_executed_equals_u_scored"]
    assert record["commit_status"] == "committed"
    if case == "post_gap":
        assert record["post_speech_audit_status"] == "failed" and record["observed_post_q"] is None
        assert "game_status" not in record
    else:
        assert record["post_speech_audit_status"] == "observed" and record["observed_post_q"]["q"]
    committed = recorder.submitted_gameplay_actions[-1]
    assert committed.actor_id == pre.current_speaker and committed.action_payload.to_value().encode("utf-8") == raw.encode("utf-8")
