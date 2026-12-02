from contextlib import contextmanager
from dataclasses import replace
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from tests.development_publication.test_development_publication import _publication
from werewolf.artifact_io import canonical_json_bytes, sha256_bytes
from werewolf.tom import experiment as experiment_module


def experiment_config(capacity):
    from werewolf.tom.experiment import ExperimentConfig
    return ExperimentConfig(max_seq_len=capacity, learning_rate=.001, weight_decay=0.,
        adam_betas=(.9, .999), adam_eps=1e-8, game_batch_size=4, rotation_cycles=1,
        initialization_seed=101, rng_seed=202, schedule_seed=303, bootstrap_seed=404,
        bootstrap_replicates=20, confidence_level=.95, recovery_cadence=7,
        device="cpu", torch_num_threads=1, source_revision="deterministic-test-source-v1",
        optimizer="adamw", scheduler="constant", deterministic_algorithms=True)


def prepared_experiment(tmp_path):
    from werewolf.tom.experiment import prepare_experiment
    _, handles = _publication(tmp_path)
    config = experiment_config(handles.public.public_view.max_structured_token_count)
    return prepare_experiment(handles.public, config, tmp_path / "experiments" / "experiment"), handles


def test_preparation_binds_five_folds_two_lineages_and_fixed_protocol(tmp_path):
    from werewolf.tom.experiment import prepare_experiment, open_experiment
    _, handles = _publication(tmp_path)
    config = experiment_config(handles.public.public_view.max_structured_token_count)
    with pytest.raises(ValueError, match="capacity"):
        prepare_experiment(handles.public, replace(config, max_seq_len=1), tmp_path / "bad")
    experiment = prepare_experiment(handles.public, config, tmp_path / "experiment")
    reopened = open_experiment(experiment.path)
    assert experiment.digest == reopened.digest
    assert experiment.manifest["temporal_conditions"] == ["implicit", "explicit_day_phase"]
    assert len(experiment.manifest["folds"]) == 5
    for fold in experiment.manifest["folds"]:
        assert fold["optimizer_steps"] == 7
        assert len(fold["training_game_ids"]) == 4
        assert not set(fold["training_game_ids"]) & set(fold["held_out_game_ids"])
        assert "paired_initial_state_digest" in fold
    assert experiment.manifest["recovery_policy"] == "deterministic_step_boundary_resume_v1"
    assert not any("training_all_alive" in p for p in experiment.manifest["file_table"])


@contextmanager
def rewritten(path, change, digest_key):
    original = path.read_bytes()
    value = json.loads(original)
    del value[digest_key]
    change(value)
    value[digest_key] = sha256_bytes(canonical_json_bytes(value))
    path.write_bytes(canonical_json_bytes(value))
    try:
        yield
    finally:
        path.write_bytes(original)


@pytest.fixture
def synthetic_git(tmp_path,monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],env=env,stderr=subprocess.PIPE,text=True).strip()
    git('init')
    git('config','user.name','Synthetic Fixture')
    git('config','user.email','fixture@example.invalid')
    git('config','commit.gpgsign','false')
    (repo/'werewolf/tom').mkdir(parents=True)
    (repo/'werewolf/tom/experiment.py').write_text('# synthetic source\n')
    (repo/'run_random.py').write_text('# synthetic entry\n')
    (repo/'.gitignore').write_text('ignored.txt\n')
    git('add','.gitignore','run_random.py','werewolf/tom/experiment.py')
    git('commit','-m','Synthetic initial source')
    monkeypatch.setattr(experiment_module,'__file__',str(repo/'werewolf/tom/experiment.py'))
    return repo,git

@pytest.mark.parametrize('change',['tracked','staged','untracked'])
def test_attest_source_rejects_dirty_git(synthetic_git, change):
    repo,git=synthetic_git
    if change == 'untracked':
        (repo / 'new.txt').write_text('untracked')
    else:
        (repo/'run_random.py').write_text('# changed\n')
        if change == 'staged':
            git('add', 'run_random.py')
    with pytest.raises(ValueError, match='clean'):
        experiment_module.attest_source()

def test_attest_source_ignores_gitignored_files(synthetic_git):
    repo,git=synthetic_git
    (repo/'ignored.txt').write_text('ignored scratch file')
    assert git('status','--porcelain=v1','--untracked-files=all')==''
    source = experiment_module.attest_source()
    assert source["source_revision"] == git("rev-parse", "HEAD")
    files = {name: sha256_bytes((repo / name).read_bytes())
             for name in ("werewolf/tom/experiment.py", "run_random.py")}
    assert source["implementation_digest"] == sha256_bytes(canonical_json_bytes(files))

def test_attest_source_rejects_unavailable_git(synthetic_git, monkeypatch):
    repo,git=synthetic_git
    def unavailable(*args, **kwargs):
        raise FileNotFoundError('git unavailable')
    monkeypatch.setattr(experiment_module,'subprocess',SimpleNamespace(check_output=unavailable,
        PIPE=subprocess.PIPE,CalledProcessError=subprocess.CalledProcessError))
    with pytest.raises(ValueError, match='unavailable'):
        experiment_module.attest_source()
