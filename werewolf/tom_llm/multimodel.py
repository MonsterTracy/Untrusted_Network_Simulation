"""共享公开输入与一次性软件身份；不包含任何推理执行器。"""

import os
from pathlib import Path
import subprocess

from werewolf.artifact_io import sha256_bytes
from werewolf.canonical_collection.game_bundle import open_split_game_bundle, read_bundle_pre_prefixes
from werewolf.tom_llm.common import digest, require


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
    env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_OPTIONAL_LOCKS='0',GIT_NO_LAZY_FETCH='1')
    def git(*args):
        return subprocess.check_output(['git','--no-optional-locks','-c','core.fsmonitor=false',
                                        '-C',str(root),*args],env=env).decode().strip()
    status = git('status','--porcelain=v1','--untracked-files=all','--',
                 'werewolf','configs/paper/tom-llm-*.json','setup.py')
    return {'schema_version':'classic7_tom_baseline_source_v1',
            'source_revision':git('rev-parse','HEAD'),'commit_tree':git('rev-parse','HEAD^{tree}'),
            'file_digests':files,'implementation_digest':digest(files),
            'source_inventory_clean':not bool(status),'source_status_digest':digest(status)}


def public_games(split, collection, selection):
    """只打开 Selection 覆盖的 Bundle 清单与公开 PRE。"""
    require(selection["split_digest"] == split.digest, "Selection/Split mismatch")
    members = {g["game_id"]: g for g in split.members(selection["scope"])}
    for game_id, bundle_digest in sorted(selection["game_bundles"].items()):
        member = members.get(game_id)
        require(member is not None and member["bundle_digest"] == bundle_digest, "Selection/Bundle mismatch")
        bundle = open_split_game_bundle(collection, split.plan, member)
        yield bundle, read_bundle_pre_prefixes(bundle)
