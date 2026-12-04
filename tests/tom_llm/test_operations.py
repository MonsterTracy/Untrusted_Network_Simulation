"""统一 CLI、一次性准备和主路径编排。"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from tests.tom_llm.conftest import Replies
from werewolf.tom_llm import operations as ops,experiment as ex
from werewolf.tom_llm import cli
from werewolf.tom_llm.common import digest


def test_only_one_public_cli_without_qualification_permit_or_parallel_entrypoints():
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest='command'))
    args = parser.parse_args(['tom-llm','--config','x.yaml','run','--run-id','raw-non-thinking','--execute-live'])
    assert args.operation=='run' and args.execute_live
    for removed in ('qualify','admit','permit','serve','open','fake','check-config','compare-epoch35','select'):
        with pytest.raises(SystemExit):
            parser.parse_args(['tom-llm',removed])
    root = Path(__file__).resolve().parents[2]
    for name in ('execution','inference','baseline_cli','server_fixed','transport','live_service','gpu_probe',
                 'candidate_client','physical_admission','live_admission','qualification_inputs','qualification_evidence'):
        assert not (root/'werewolf/tom_llm'/ (name+'.py')).exists()
    assert not list((root/'scripts').glob('*tom_multimodel*'))


def config_for(run):
    return {"output_root": str(run.root.parent), "split": "/split", "collection": "/collection",
            "checkpoint": "/checkpoint", "gpu_uuid": "GPU-test", "model_directory": "/model",
            "environment_prefix": "/env"}


def test_config_rejects_old_execution_settings_and_duplicate_keys(make_run, tmp_path):
    c = config_for(make_run())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c))
    assert ops.load_config(path) == c
    path.write_text(json.dumps({**c, "permit": "old"}))
    with pytest.raises(ValueError, match="configuration fields"):
        ops.load_config(path)
    path.write_text('{"model":{},"model":{}}')
    with pytest.raises(ValueError, match="duplicate"):
        ops.load_config(path)


def test_over_budget_preparation_writes_nothing(make_run, tmp_path):
    with pytest.raises(ValueError, match="budget"):
        make_run(count=7681)
    assert not (tmp_path / "raw-non-thinking").exists()


def test_incomplete_development_population_or_dirty_source_rejected_before_assets(development, monkeypatch, tmp_path):
    kwargs = dict(run_id="raw-non-thinking", runtime={}, **development.kwargs)
    monkeypatch.setattr(ex, "source_identity", lambda: {"source_inventory_clean": False})
    with pytest.raises(ValueError, match="committed Source"):
        ex.prepare_run(tmp_path / "formal", **kwargs)
    monkeypatch.setattr(ex, "source_identity", lambda: {"source_inventory_clean": True})
    original = ex.open_selection
    def incomplete(*args, **kw):
        split, selection = original(*args, **kw)
        return split, {**selection, "game_bundles": {}}
    monkeypatch.setattr(ex, "open_selection", incomplete)
    with pytest.raises(ValueError, match="incomplete or different frozen Development"):
        ex.prepare_run(tmp_path / "formal", **kwargs)
    assert not (tmp_path / "formal").exists()


def test_source_changed_blocks_resume(make_run,monkeypatch):
    run = make_run()
    monkeypatch.setattr(ex,'source_identity',lambda:{'different':'source'})
    with pytest.raises(ValueError,match='Source changed'):
        ex.open_run(run.root,check_source=True)


def test_mock_record_cannot_masquerade_as_formal(make_run):
    run = make_run()
    from werewolf.artifact_io import canonical_json_bytes, publish_artifact, read_artifact_file

    record = {**run.record, "mode": "live"}
    replacement = run.root.parent / "forged"
    publish_artifact(replacement / "contract", manifest_fields={
        "artifact_type": "tom_baseline_run", "schema_version": ex.VERSION, "scope": "development", "record_digest": digest(record),
    }, files={"record.json": canonical_json_bytes(record),
              "requests.jsonl": read_artifact_file(run.artifact, "requests.jsonl")})
    with pytest.raises(ValueError, match="live preparation"):
        ex.open_run(replacement)


def test_single_service_start_and_stop_for_whole_model(make_run,monkeypatch):
    from werewolf.tom_llm import service_manager as sm,live_runner as lr,deployment as dep
    run = make_run()
    runtime = {'argv_options':{'port':18581,'model':'m'},'environment_prefix':'e','gpu_uuid':'GPU-test'}
    run.record['runtime'] = runtime
    run.record['mode'] = 'live'
    args = SimpleNamespace(execute_live=True,model=run.key,run_id=run.record['run_id'],resume=False)
    c = config_for(run)
    monkeypatch.setattr(ops.sys,'platform','linux')
    monkeypatch.setattr(ops,'open_run',lambda *a,**kw:run)
    monkeypatch.setattr(dep,'profile',lambda *a,**kw:runtime)
    transport = Replies()
    monkeypatch.setattr(lr,'HttpTransport',lambda *a,**kw:transport)
    events = []
    class Manager:
        def __init__(self, *, root, spec, runtime, model_evidence, owner):
            assert root == run.root and spec is run.spec and runtime is run.record['runtime']
            assert model_evidence == run.record['model_evidence']
            assert owner == {'run_digest':run.artifact.manifest_digest}
        def start(self,**kw):
            events.append('start')
        def stop(self,**kw):
            events.append('stop')
        def guard(self):
            pass
    monkeypatch.setattr(sm,'Service',Manager)
    result = ops.execute(c,args)
    assert result.manifest['artifact_type']=='tom_baseline_predictions'
    assert len(transport.calls)==len(run.tasks) and events==['start','stop']
    args.resume = True
    ops.execute(c,args)
    assert events==['start','stop']


def test_unknown_blocks_before_model_start(make_run,monkeypatch):
    from werewolf.tom_llm.live_runner import Journal
    from werewolf.tom_llm import service_manager as sm
    run = make_run()
    from werewolf.tom_llm.model_spec import wire
    Journal(run).append('dispatch',{'wire_digest':digest(wire(run.tasks[0],run.spec,run.record['execution']))})
    run.record['mode'] = 'live'
    monkeypatch.setattr(ops.sys,'platform','linux')
    monkeypatch.setattr(ops,'open_run',lambda *a,**kw:run)
    monkeypatch.setattr(sm,'Service',lambda *a:pytest.fail('unknown request must block before loading'))
    args = SimpleNamespace(execute_live=True,model=run.key,run_id=run.record['run_id'],resume=True)
    with pytest.raises(ValueError,match='unknown'):
        ops.execute(config_for(run),args)


def test_status_reads_no_cohort_source_or_model(make_run,monkeypatch):
    from werewolf.tom_llm import physical
    run = make_run()
    monkeypatch.setattr(ex,'public_games',lambda *a:pytest.fail('Cohort in status'))
    monkeypatch.setattr(ex,'source_identity',lambda:pytest.fail('Source scan in status'))
    monkeypatch.setattr(physical,'verify_model',lambda *a:pytest.fail('weights in status'))
    args = SimpleNamespace(config='unused',operation='status',run_id=run.record['run_id'])
    monkeypatch.setattr(ops,'load_config',lambda _:config_for(run))
    result = ops.dispatch(args)
    assert result['completed_requests']==0 and result['request_count']==len(run.tasks)


def test_old_execution_artifact_never_upgraded(tmp_path):
    from werewolf.artifact_io import publish_artifact
    root = tmp_path/'historic'
    artifact = publish_artifact(root/'contract',manifest_fields={'artifact_type':'tom_baseline_run',
        'schema_version':'classic7_suspicion_distribution_execution'},files={})
    before = {str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):
        ex.open_run(root)
    assert before=={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_mock_cannot_reach_service_constructor(make_run,monkeypatch):
    from werewolf.tom_llm import service_manager as sm
    run = make_run()
    monkeypatch.setattr(ops.sys,'platform','linux')
    monkeypatch.setattr(ops,'open_run',lambda *a,**kw:run)
    monkeypatch.setattr(sm,'Service',lambda *a:pytest.fail('Mock must not load a real model'))
    args = SimpleNamespace(execute_live=True,model=run.key,run_id=run.record['run_id'],resume=False)
    with pytest.raises(ValueError,match='CPU/Mock'):
        ops.execute(config_for(run),args)


def test_smoke_selects_short_median_long_and_missing_phase():
    tasks = [{"game_id": name, "boundary_id": "pre"} for name in ("a", "b", "c", "d", "e")]
    phases = {(t["game_id"], "pre"): "pk" if t["game_id"] == "d" else "discussion" for t in tasks}
    assert ex.smoke_positions(tasks, [10, 20, 30, 40, 60], phases) == [0, 2, 3, 4]


def test_old_directory_cannot_receive_new_outputs(tmp_path, monkeypatch):
    root = tmp_path / "development"
    monkeypatch.setattr(ex, "HISTORICAL_ROOT", root)
    with pytest.raises(ValueError, match="historical"):
        ex.new_destination(root / "raw-thinking")
    assert not root.exists()
