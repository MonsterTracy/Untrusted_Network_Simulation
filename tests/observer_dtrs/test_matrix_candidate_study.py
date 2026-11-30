"""固定 PRE 真实候选入口的合成封存联结与 Mock 请求回归。"""

import json
import re
from types import SimpleNamespace

import pytest

from scripts import observer_dtrs_matrix_candidates as study
from tests.observer_dtrs.test_matrix_planner import HEAD, P, TEAM, _reply, discussion, panel_for
from tests.observer_dtrs.test_speech_consequences import model, parent_matrix, predictor
from werewolf.agents.gpt_agent import GPTAgent
from werewolf.artifact_io import canonical_json_bytes, canonical_jsonl_bytes, publish_artifact
from werewolf.backends.openai_compatible import OpenAICompatibleBackend
from werewolf.observer_dtrs import report_state_probability as probability
from werewolf.speech.speech_perceiver import SpeechPerceiver


def _item():
    pre = discussion(((P[0], (("point_as_werewolf", P[2]), ("oppose", P[2]), ("vote_intent", P[2]),
                              ("vote_intent", P[5]))),
                      (P[1], (("point_as_werewolf", P[5]),))))
    panel = panel_for(pre, joint=(.3, .28, .24, .18), overrides={P[1]: (.09, .46, .45, 0.)})
    prepared = study.diagnostic.prepare(pre, TEAM)
    mechanism = study.diagnostic.compare(pre, TEAM, panel, prepared=prepared)
    entry = {"game_id": pre.game_id, "boundary_id": pre.boundary_id, "position": "discussion_middle",
             "alive_wolves": 2, "fold": 1}
    return entry, pre, TEAM, parent_matrix(pre), panel, prepared, mechanism, {"scope": "sealed_outer_fold_parent_predictions"}


class Client:
    def __init__(self, *, fail_free=False, fail_parser_at=None):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.request))
        self.prompts = {}
        self.fail_free = fail_free
        self.actor_count = 0
        self.actor_attempts = 0
        self.parser_attempts = 0
        self.fail_parser_at = fail_parser_at

    def with_options(self, *, max_retries):
        assert max_retries == 0
        return self

    def request(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        fmt = kwargs.get("response_format")
        if fmt and fmt["json_schema"]["name"] in ("matrix_discussion_plans", "free_discussion_plans"):
            assert "PRE-SPEECH PRIVATE BELIEF" not in prompt
            assert "FIXED PRE PUBLIC HISTORY AND SPEAKER-LEGAL TEAM" in prompt
            name = fmt["json_schema"]["name"]
            self.prompts.setdefault(name, []).append(prompt)
            props = fmt["json_schema"]["schema"]["properties"]
            if name == "matrix_discussion_plans":
                data = json.loads(prompt.split("\n\nDISCUSSION ACTION SEMANTICS")[0].splitlines()[-1])
                assert kwargs["max_tokens"] == 512 and 6145 + kwargs["max_tokens"] <= 8192
                plans = _reply(data["joint_options_by_cell"])["plans"]
            else:
                assert kwargs.get("max_tokens") in (None, 2048)
                count = props["plans"]["minItems"]
                assert count == props["plans"]["maxItems"] > 2
                assert all(field not in prompt for field in ("main_action_indices", "task_index", "Self-I", "Team-V"))
                plans = [{"public_content_selection": {"mode": "none"}, "public_vote_stance_index": 0}
                         for _ in range(count)]
                if self.fail_free:
                    plans.pop()
            content = json.dumps({"plans": plans, "preferred_index": int(not self.fail_free)})
        elif "已经冻结的公开表达意图" in prompt:
            self.actor_attempts += 1
            if self.actor_attempts == 1:
                content = "player8 的意见。"  # 原生 Actor 校验失败，仅重试这一次兑现。
            else:
                self.actor_count += 1
                content = f"这段公开发言还有分歧。候选{self.actor_count}。"
        else:
            self.parser_attempts += 1
            if self.parser_attempts == self.fail_parser_at:
                raise RuntimeError("synthetic provider failure")
            speaker = re.search(r"当前发言者：(player[1-7])", prompt).group(1)
            match = re.search(r"候选(\d+)", prompt)
            # 文本可变，只有每第三个候选有非空 V1。
            content = f"{speaker} | point_as_non_werewolf | {speaker}" if int(match.group(1)) % 3 == 0 else "NONE"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                               usage={"prompt_tokens": 6145, "completion_tokens": 180})


@pytest.mark.parametrize("fail_free", [False, True])
def test_fixed_pre_reuses_native_scoring_and_records_request_contract(model, predictor, fail_free):
    item = _item()
    before = item[1].to_record()
    client = Client(fail_free=fail_free)
    backend = OpenAICompatibleBackend(client=client, default_model="mock", supports_json_schema=True)
    actor = GPTAgent(backend=backend, model_name="mock")
    result = study.evaluate_pre(item, model=model, head=HEAD, agent=actor,
                                perceiver=SpeechPerceiver(backend=backend, model_name="mock"), predictor=predictor)
    assert item[1].to_record() == before
    json.loads(canonical_json_bytes(result))
    first, mate, free = (result["arms"][arm] for arm in study.ARMS)
    assert free["requested_candidates"] == first["requested_candidates"] > 2
    assert free["active_task_indices"] is None
    assert first["requested_candidates"] == item[6]["arms"]["3wd"]["budget"]
    assert mate["requested_candidates"] == item[6]["arms"]["map-2wd"]["budget"]
    assert first["timing"]["retries"] == 1
    assert first["timing"]["requests"] == 2 + 2 * first["requested_candidates"]
    assert first["metrics"]["parser_none"] and first["metrics"]["same_input_collisions"]
    assert result["noopt"]["selected_index"] == first["selection"]["preferred_index"]
    assert result["noopt"]["additional_requests"] == 0
    assert sum(pool["timing"]["forward_calls"] for pool in result["arms"].values()) == 2
    assert result["parent_probability"]["scope"] == "sealed_outer_fold_parent_predictions"
    if fail_free:
        assert free["status"] == "failed" and free["selection"]["selected_index"] is None
        assert free["timing"]["requests"] == 1
        assert result["paired"]["free_minus_matrix_3wd"]["selected_model_input_differs"] is None
    else:
        assert free["metrics"]["distinct_ordered_plans"] == 1
        assert free["metrics"]["identical_plan_copies"] == free["requested_candidates"] - 1
        assert free["timing"]["logical_calls"]["cognition"] == 1
    summary = study.summarize([result])
    assert summary["pres"] == 1 and summary["strata"]["2_wolf"]["pres"] == 1


def test_parser_provider_failure_keeps_previous_evidence_and_other_arms(model, predictor):
    client = Client(fail_parser_at=2)
    backend = OpenAICompatibleBackend(client=client, default_model="mock", supports_json_schema=True)
    result = study.evaluate_pre(_item(), model=model, head=HEAD, agent=GPTAgent(backend=backend, model_name="mock"),
                                perceiver=SpeechPerceiver(backend=backend, model_name="mock"), predictor=predictor)
    pool = result["arms"]["3wd"]
    assert pool["status"] == "failed" and pool["selection"]["selected_index"] is None
    assert pool["stage"] == "parser" and pool["metrics"]["parser_failed"] == 1
    assert pool["metrics"]["parser_ok"] == 1 and pool["candidates"][0]["v1_parse"]["parse_status"] == "ok"
    assert pool["operations"][-1]["requests"][0]["status"] == "request_error"
    assert result["noopt"]["selected_index"] is None
    assert all(result["arms"][arm]["status"] == "ok" for arm in ("map-2wd", "free-3wd"))


def test_cohort_must_reproduce_seal_before_generation(tmp_path, monkeypatch):
    _, pre, team, q, panel, _, rebuilt, _ = _item()
    entries = [dict(game_id=f"mock-game-{i:06d}", boundary_id=pre.boundary_id, fold=1, alive_wolves=2)
               for i in range(30)]
    expected = {"publication_digest": "dev", "candidate_jsonl_sha256": "input",
                "e1_manifest_digest": "e1", "teammate_manifest_digest": "mate",
                "six_risk_manifest_digest": study.matrix.RISK_DIGEST}

    def publish(name, kind, files, **fields):
        return publish_artifact(tmp_path / name, manifest_fields={
            "artifact_type": kind, "schema_version": kind, "artifact_identity": name, **fields}, files=files)

    archive = publish("mechanism", study.MECHANISM_TYPE,
                      {"records.jsonl": canonical_jsonl_bytes({**entry, **rebuilt} for entry in entries)}, **expected)
    base = {"selected_method": probability.MULTINOMIAL, "best_lambda": {probability.MULTINOMIAL: .01},
            "selection_folds": [0, 2, 3]}
    e1 = publish("e1", probability.ARTIFACT_TYPE, {"results.json": canonical_json_bytes({
        "outer_selection": {str(i): base for i in range(4)}})})
    mate = publish("mate", study.matrix.TEAMMATE_TYPE, {"results.json": canonical_json_bytes({
        "outer_selection": {"1": {"selection_folds": [0, 2, 3], "best_lambda": {"tom_conditioned": .03}}},
        "e1_oof_selections": {"1": {"method": probability.MULTINOMIAL, "lambda": .01}}})})
    monkeypatch.setattr(study, "MECHANISM_DIGEST", archive.manifest_digest)
    monkeypatch.setattr(study.replay, "load_candidate_inputs", lambda *_: {
        study.candidates.pre_key(entry): (pre, team, q) for entry in entries})
    monkeypatch.setattr(study.diagnostic, "archived_panels", lambda *_: {
        study.candidates.pre_key(entry): panel for entry in entries})
    monkeypatch.setattr(study.candidates, "bind_q", lambda _, value: value)
    plan = {"sources": {"publication_digest": "dev"}, "selected": entries}
    # 替换模拟身份字段，仅让测试集中于封存逐条联结与折别。
    monkeypatch.setattr(study, "open_artifact_envelope",
                        lambda path, **_: e1 if path.name == "e1" else archive)
    mate_ref = SimpleNamespace(manifest_digest="mate")
    read = study.read_artifact_file
    monkeypatch.setattr(study, "read_artifact_file", lambda env, name: read(mate if env is mate_ref else env, name))
    cohort = study.load_cohort(tmp_path / "mechanism", plan, "input", None, mate_ref, tmp_path / "e1", "e1")
    assert len(cohort) == 30 and cohort[0][-1]["teammate"]["lambda"] == .03
    assert cohort[0][-1]["e1"]["train_folds"] == [0, 2, 3]
    with pytest.raises(ValueError, match="封存机制诊断来源"):
        study.load_cohort(tmp_path / "mechanism", plan, "changed", None, mate_ref, tmp_path / "e1", "e1")
    plan["selected"] = list(reversed(entries))
    with pytest.raises(ValueError, match="无法重现封存机制 PRE"):
        study.load_cohort(tmp_path / "mechanism", plan, "input", None, mate_ref, tmp_path / "e1", "e1")


def test_matrix_transport_constrains_auxiliary_fields_per_cell():
    from werewolf.agents.llm_agent import day_cognition_response_format, matrix_joint_options
    from werewolf.agents.prompt_template_v0 import project_discussion_content_indices, project_discussion_vote_stances

    _, _, _, _, panel, prepared, _, _ = _item()
    alive, _, snapshot, table = prepared
    active = study.matrix.active_tasks(table, study.matrix.permissions(panel, double=len(alive) == 2, arm="3wd"))
    schema = day_cognition_response_format(supports_json_schema=True, candidate_snapshot=snapshot,
                                           claim_ids=(), matrix_tasks=active)["json_schema"]["schema"]
    plans = schema["properties"]["plans"]
    assert plans["type"] == "object" and plans["required"] == list(active)
    for cell, options in matrix_joint_options(active).items():
        rule = plans["properties"][cell]
        vote = cell.endswith("-V")
        for joint, (_, main) in enumerate(options):
            fields, = (v["properties"] for v in rule.get("anyOf", [rule])
                       if joint in v["properties"]["joint_index"]["enum"])
            if vote and main == 0:
                assert set(fields) == {"joint_index"}
                continue
            if vote:
                assert set(fields) == {"joint_index", "content"}
                options = fields["content"]["oneOf"]
                assert [v["properties"]["mode"]["enum"][0] for v in options] == ["none", "one", "two"]
                assert options[2]["properties"]["first_index"]["enum"] == list(project_discussion_content_indices(snapshot))
            else:
                assert set(fields) == {"joint_index", "aux_rank", "vote"}
                assert fields["aux_rank"]["enum"] == list(range(len(project_discussion_content_indices(snapshot))))
                assert fields["vote"]["enum"] == list(range(len(project_discussion_vote_stances(snapshot))))


def test_cognition_400_preserves_only_redacted_rejection_details():
    import httpx
    import openai

    from werewolf.backends import BackendError
    from werewolf.backends.openai_compatible import model_request_context

    class Rejected(Client):
        api_key = "synthetic-secret-credential"

        def request(self, **kwargs):
            response = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
            raise openai.BadRequestError("wrapped error", response=response, body={"error": {
                "message": "schema rejected at plans; Authorization: Bearer very-private-token; synthetic-secret-credential",
                "code": 400, "private_metadata": "must-not-log",
            }})

    backend = OpenAICompatibleBackend(client=Rejected(), default_model="mock", supports_json_schema=True)
    records = []
    with model_request_context(records, gameplay_only=True, method="3wd:cognition"), pytest.raises(BackendError):
        backend.chat(messages=[{"role": "user", "content": "never log the prompt"}])
    detail = records[0]["provider_error"]
    assert detail["http_status"] == 400 and "schema rejected at plans" in detail["message"]
    assert "very-private-token" not in json.dumps(detail)
    assert "synthetic-secret-credential" not in json.dumps(detail)
    assert "must-not-log" not in json.dumps(detail)


def test_cognition_only_probe_requests_one_batch_and_no_actor():
    client = Client()
    backend = OpenAICompatibleBackend(client=client, default_model="mock", supports_json_schema=True)
    row = study.evaluate_cognition_case(_item(), agent=GPTAgent(backend=backend, model_name="mock", gameplay_max_tokens=2048))
    assert row["status"] == "ok" and row["requested_candidates"] == row["legal_plans"] > 2
    assert len(row["requests"]) == 1 and row["requests"][0]["status"] == "response_received"
    assert row["context_headroom"] == 8192 - 6145 - 512
    assert row["first_pass_ok"] and not row["correction_attempted"]
    assert client.actor_attempts == client.parser_attempts == 0


@pytest.mark.parametrize("failure", ["once", "twice", "joint", "vote"])
def test_cognition_correction_is_bounded_and_only_for_auxiliary_indices(failure):
    class InvalidIndex(Client):
        def __init__(self):
            super().__init__()
            self.calls = []

        def request(self, **kwargs):
            response = super().request(**kwargs)
            self.calls.append(kwargs)
            response.usage["prompt_tokens"] += len(self.calls)
            if len(self.calls) == 1 or failure == "twice":
                message = response.choices[0].message
                value = json.loads(message.content)
                cell = next(plan for plan in value["plans"].values() if "aux_rank" in plan)
                if failure == "vote":
                    next(plan for name, plan in value["plans"].items() if name.endswith("-V"))["content"] = [7, 7]
                else:
                    cell["joint_index" if failure == "joint" else "aux_rank"] = 999
                message.content = json.dumps(value)
            return response

    client = InvalidIndex()
    backend = OpenAICompatibleBackend(client=client, default_model="mock", supports_json_schema=True)
    row = study.evaluate_cognition_case(_item(), agent=GPTAgent(backend=backend, model_name="mock", temperature=.6))
    assert row["status"] == ("ok" if failure in ("once", "vote") else "failed")
    assert not row["first_pass_ok"] and row["correction_attempted"] == (failure != "joint")
    assert client.actor_attempts == client.parser_attempts == 0
    if failure == "joint":
        assert len(client.calls) == 1
        return
    assert [record["attempt"] for record in row["requests"]] == [1, 2]
    first, second = client.calls
    assert {key: value for key, value in first.items() if key != "messages"} == {
        key: value for key, value in second.items() if key != "messages"}
    initial_prompt = first["messages"][0]["content"]
    correction = second["messages"][0]["content"].removeprefix(initial_prompt)
    details = row["requests"][0]["validation_error_details"]
    if failure == "vote":
        assert details["invalid_field"] == "content" and "content" in correction
        assert row["context_headroom"] == 8192 - 6147 - 512
        return
    assert f"{details['cell']}.aux_rank" in correction and "999" not in correction
    assert details["aux_rank"] == 999 and details["aux_content_index"] is None and details["vote"] == 0
    assert details["invalid_fields"] == {"aux_rank": [0, len(details["legal_aux_content_indices"])]}
    assert details["main_action_index"] not in details["legal_aux_content_indices"]
    assert row["context_headroom"] == 8192 - 6147 - 512


def test_probe_selects_only_four_pres_from_prior_frozen_3wd(tmp_path, monkeypatch):
    rows, cohort = [], []
    kind = study.COGNITION_CHECK_TYPE
    for game, size in (("001785", 6), ("000508", 3), ("002745", 2), ("000044", 1)):
        entry = {"game_id": f"mock-game-{game}-seed-1", "boundary_id": f"pre-{game}"}
        record = {**entry, "status": "ok" if size == 1 else "failed", "requested_candidates": size}
        rows.extend({**record, "arm": arm} for arm in study.matrix.ARMS)
        cohort.append((entry, None, None, None, None, None,
                       {"arms": {arm: {"budget": size} for arm in study.matrix.ARMS}}))
    artifact = publish_artifact(tmp_path / "baseline", manifest_fields={
        "artifact_type": kind, "schema_version": kind, "artifact_identity": "baseline",
        "mechanism_manifest_digest": study.MECHANISM_DIGEST,
    }, files={"records.jsonl": canonical_jsonl_bytes(rows)})
    monkeypatch.setattr(study, "PRIOR_COGNITION_DIGEST", artifact.manifest_digest)
    selected = study.select_cognition_cases(tmp_path / "baseline", cohort)
    assert [(row[0]["boundary_id"], size, status) for row, size, status in selected] == [
        ("pre-000044", 1, "ok"), ("pre-002745", 2, "failed"),
        ("pre-000508", 3, "failed"), ("pre-001785", 6, "failed"),
    ]
    assert study.select_cognition_cases(tmp_path / "baseline", cohort, single=True) == selected[-1:]
    with pytest.raises(ValueError, match="PRE 或预算与原实验不符"):
        study.select_cognition_cases(tmp_path / "baseline", cohort[1:])
