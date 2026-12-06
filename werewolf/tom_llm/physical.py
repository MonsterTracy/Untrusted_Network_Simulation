"""运行开始的轻量资产检查；不读取大权重内容或发布资格 Receipt。"""

from pathlib import Path

from werewolf.tom_llm.common import digest, require, strict_json
from werewolf.tom_llm.model_spec import BASELINE_MODEL, ROOT
from werewolf.artifact_io import sha256_bytes

ASSET_PATH = ROOT/'configs/paper/tom-llm-physical-assets-v1.json'


def verify_model(spec, directory):
    """沿用历史已核验资产：登记版本、分片覆盖及 stat，不冒充新的完整 SHA 核验。"""
    root = Path(directory).absolute()
    require(root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents)),'model directory missing/symlink')
    if spec.key == BASELINE_MODEL:
        return _verify_qwen35(spec, root)
    expected = strict_json(ASSET_PATH.read_bytes())[spec.key]
    require(expected['revision']==spec.record()['revision'], 'registered model revision mismatch')
    files = expected['files']
    metadata = expected.get('huggingface_download_metadata', False)
    stats = {}
    for name,wanted in files.items():
        path = root/name
        require(path.is_file() and not any(p.is_symlink() for p in (path,*path.parents)),
                'model asset missing/symlink')
        stat = path.stat()
        require(stat.st_size==wanted['bytes'],'model asset size mismatch')
        if not name.endswith('.safetensors') and wanted.get('sha256'):
            require(sha256_bytes(path.read_bytes())==wanted['sha256'],'small model/tokenizer asset identity drift')
        if metadata:
            receipt = root / '.cache/huggingface/download' / (name + '.metadata')
            require(receipt.is_file() and not any(p.is_symlink() for p in (receipt, *receipt.parents)),
                    'snapshot download metadata missing/symlink: ' + name)
            with receipt.open(encoding='utf-8') as stream:
                require(stream.readline().strip() == expected['revision'], 'registered model revision mismatch: ' + name)
        stats[name] = [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]
    if not metadata:
        marker = root / 'HF_REVISION'
        require(marker.is_file() and not marker.is_symlink()
                and marker.read_text()==expected['revision']+'\n', 'registered model revision mismatch')
    weights = {n for n in files if n.endswith('.safetensors')}
    if expected.get("single_safetensors"):
        require(weights == {"model.safetensors"}
                and {p.name for p in root.glob("*.safetensors")} == weights
                and not (root / "model.safetensors.index.json").exists()
                and not (root / "model.safetensors.index.json").is_symlink(),
                "single safetensors layout drift")
    else:
        index = strict_json((root/'model.safetensors.index.json').read_bytes())
        require(set(index['weight_map'].values())==weights, 'model shard/index mismatch')
    return {'directory':str(root),'revision':expected['revision'],'files':stats,
            'verification':'revision_index_and_stat','full_weight_sha_verified':False,
            'registered_asset_spec_digest':digest(expected),'weights_loaded':False}


def _verify_qwen35(spec, root):
    """绑定已有快照的小文件和分片 stat，服务启动时用同一函数回读。"""
    row = spec.record()
    required = {"HF_REVISION", "config.json", "chat_template.jinja", "tokenizer.json",
                "tokenizer_config.json", "model.safetensors.index.json"}
    paths = {p.name: p for p in root.iterdir() if not p.is_dir() or p.is_symlink()}
    require(required <= paths.keys() and all(p.is_file() and not p.is_symlink() for p in paths.values()),
            "native Qwen3.5 assets missing or symlinked")
    require(paths["HF_REVISION"].read_text().strip() == row["revision"], "Qwen3.5 revision mismatch")
    require(strict_json(paths["config.json"].read_bytes())["model_type"] == "qwen3_5", "Qwen3.5 config mismatch")
    shards = set(strict_json(paths["model.safetensors.index.json"].read_bytes())["weight_map"].values())
    require(len(shards) == 4 and shards == {name for name in paths if name.endswith(".safetensors")},
            "Qwen3.5 weight index/shard mismatch")
    stats, small = {}, {}
    for name, path in paths.items():
        st = path.stat()
        require(st.st_size > 0, "empty model asset")
        stats[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
        if name not in shards:
            require(st.st_size <= 64 * 1024 * 1024, f"unexpected large non-shard asset: {name}")
            small[name] = sha256_bytes(path.read_bytes())
    return {"directory": str(root), "revision": row["revision"], "files": stats,
            "small_asset_sha256": small, "verification": "revision_index_and_stat",
            "full_weight_sha_verified": False, "weights_loaded": False}
