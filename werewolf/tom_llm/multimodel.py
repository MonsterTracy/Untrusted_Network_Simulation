"""共享公开输入与一次性软件身份；不包含任何推理执行器。"""

import os
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

from werewolf.artifact_io import sha256_bytes
from werewolf.canonical_collection.game_bundle import open_split_game_bundle, read_bundle_pre_prefixes
from werewolf.tom_llm.common import digest, require

SET_HISTORICAL_REVISION = "c0f60e0a47a00e11bb7557048bd6247db823c5fe"
SET_EXPANSION_REVISION = "d22201db3e38aff31a1fed7c35b044b0fcb9d0b9"
SET_TEST_REVISION = "9c25b1d71267a00ca2e4d30419706ccdca04246a"
SET_AUDITED_FILES = {
    "configs/paper/tom-llm-models-v1.json",
    "configs/paper/tom-llm-physical-assets-v1.json",
    "werewolf/tom_llm/baseline_analysis.py",
    "werewolf/tom_llm/deployment.py",
    "werewolf/tom_llm/model_spec.py",
    "werewolf/tom_llm/multimodel.py",
    "werewolf/tom_llm/operations.py",
    "werewolf/tom_llm/physical.py",
    "werewolf/tom_llm/reference.py",
    "werewolf/tom_llm/task.py",
}


def _git(*args):
    root = Path(__file__).resolve().parents[2]
    env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1')
    return subprocess.check_output(['git', '--no-optional-locks', '-c', 'core.fsmonitor=false',
                                    '-C', str(root), *args], env=env)


def _source_record(revision, tree, files, status):
    return {'schema_version':'classic7_tom_baseline_source_v1',
            'source_revision':revision,'commit_tree':tree,
            'file_digests':files,'implementation_digest':digest(files),
            'source_inventory_clean':not bool(status),'source_status_digest':digest(status)}


def source_identity():
    """每次运行开始和结束各核验一次实际源码，不在逐请求路径扫描。"""
    root = Path(__file__).resolve().parents[2]
    paths = list((root/'werewolf').rglob('*.py'))
    paths += list((root/'werewolf/tom_llm/assets').iterdir())
    paths += list((root/'werewolf/tom_llm').rglob('*.jinja'))
    paths += list((root/'configs/paper').glob('tom-llm-*.json'))
    paths += [root/'setup.py']
    files = {}
    for path in sorted(set(paths)):
        require(path.is_file() and not any(p.is_symlink() for p in (path,*path.parents)), 'Source symlink')
        files[path.relative_to(root).as_posix()] = sha256_bytes(path.read_bytes())
    status = _git('status','--porcelain=v1','--untracked-files=all','--',
                  'werewolf','configs/paper/tom-llm-*.json','setup.py').decode().strip()
    return _source_record(_git('rev-parse','HEAD').decode().strip(),
                          _git('rev-parse','HEAD^{tree}').decode().strip(), files, status)


def committed_source(revision):
    """只用 Git 对象重建原 Source 清单，不恢复历史 Checkout。"""
    require(len(revision) == 40 and all(c in '0123456789abcdef' for c in revision), "invalid Source commit")
    require(_git('rev-parse', revision + '^{commit}').decode().strip() == revision, "Source commit drift")
    tree = _git('rev-parse', revision + '^{tree}').decode().strip()
    data = _git('archive', '--format=tar', revision, 'werewolf', 'configs/paper', 'setup.py')
    files = {}
    with tarfile.open(fileobj=BytesIO(data)) as archive:
        for entry in archive:
            p = Path(entry.name)
            if entry.isdir():
                continue
            controlled = (p == Path('setup.py')
                          or p.is_relative_to('werewolf') and p.suffix == '.py'
                          or p.parent == Path('werewolf/tom_llm/assets')
                          or p.is_relative_to('werewolf/tom_llm') and p.suffix == '.jinja'
                          or p.parent == Path('configs/paper') and p.match('tom-llm-*.json'))
            if controlled:
                require(entry.isfile(), "nonregular file in committed Source")
                files[p.as_posix()] = sha256_bytes(archive.extractfile(entry).read())
    return _source_record(revision, tree, files, '')


def audit_set_compatibility(current):
    """将历史 Seal 评估限制在有精确库存审查记录的评分提交。"""
    revision = current["source_revision"]
    require(current == committed_source(revision), "scoring Source does not match its Git commit")
    trailer = _git('show', '-s', '--format=%(trailers:key=TomBaseline-Set-Compatibility,valueonly)', revision)
    require(trailer.decode().strip() == current["implementation_digest"], "scoring Source lacks the Set audit")
    require(_git('merge-base', SET_HISTORICAL_REVISION, revision).decode().strip() == SET_HISTORICAL_REVISION,
            "historical Source is not an ancestor")
    historical = committed_source(SET_HISTORICAL_REVISION)
    changed = _source_diff(historical, current)
    require(set(changed) <= SET_AUDITED_FILES, "unaudited scientific Source change")
    return historical, changed


def _source_diff(previous, current):
    before, after = previous["file_digests"], current["file_digests"]
    return {k: [before.get(k), after.get(k)] for k in sorted(before.keys() | after.keys())
            if before.get(k) != after.get(k)}


def audit_set_epoch35_source(current):
    """仅核验部署修复前已封存的 Set Development Epoch 35 来源。"""
    require(_git("merge-base", SET_EXPANSION_REVISION, current["source_revision"]).decode().strip()
            == SET_EXPANSION_REVISION, "Epoch 35 expansion Source is not an ancestor")
    previous = committed_source(SET_EXPANSION_REVISION)
    require(set(_source_diff(previous, current)) <= {
        "werewolf/tom_llm/deployment.py", "werewolf/tom_llm/multimodel.py", "werewolf/tom_llm/reference.py",
    }, "unaudited Epoch 35 Source change")
    return previous


def audit_set_test_source(current):
    """只允许已审阅的输出协议变更复用原 Set Test。"""
    revision = current["source_revision"]
    require(current == committed_source(revision), "Distribution scoring Source does not match its Git commit")
    require(_git("merge-base", SET_TEST_REVISION, revision).decode().strip() == SET_TEST_REVISION,
            "Set Test Source is not an ancestor")
    previous = committed_source(SET_TEST_REVISION)
    changed = _source_diff(previous, current)
    allowed = {"baseline_analysis", "evaluation", "experiment", "multimodel", "operations", "prompt", "task"}
    require(set(changed) <= {f"werewolf/tom_llm/{name}.py" for name in allowed},
            "unaudited Set Test Source change")
    return previous, changed


def public_games(split, collection, selection):
    """只打开 Selection 覆盖的 Bundle 清单与公开 PRE。"""
    require(selection["split_digest"] == split.digest, "Selection/Split mismatch")
    members = {g["game_id"]: g for g in split.members(selection["scope"])}
    for game_id, bundle_digest in sorted(selection["game_bundles"].items()):
        member = members.get(game_id)
        require(member is not None and member["bundle_digest"] == bundle_digest, "Selection/Bundle mismatch")
        bundle = open_split_game_bundle(collection, split.plan, member)
        yield bundle, read_bundle_pre_prefixes(bundle)
