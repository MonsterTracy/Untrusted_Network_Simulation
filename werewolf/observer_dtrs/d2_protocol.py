"""Versioned D2 execution contract; historical proposal remains unchanged."""
from dataclasses import dataclass
import json
from pathlib import Path

from werewolf.artifact_io import canonical_json_bytes, sha256_bytes

VERSION = "observer_dtrs_d2_execution_protocol_v1"
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/observer_dtrs/d2-execution-v1.json"
# Pin the reviewed configuration, not a mutable path or an uncommitted Git HEAD.
CONFIG_DIGEST = "c76940b446ffaa3dc9e873620fe775a3b64db8544d0c5190a49778a2e48a6c20"


@dataclass(frozen=True)
class FrozenProtocol:
    payload: bytes

    def __post_init__(self):
        record = json.loads(self.payload)
        if (canonical_json_bytes(record) != self.payload
                or sha256_bytes(self.payload) != CONFIG_DIGEST
                or record["status"] != "FROZEN_NOT_RUN"):
            raise ValueError("unsupported or changed frozen D2 execution protocol")

    @property
    def record(self):
        return json.loads(self.payload)

    @property
    def digest(self):
        return sha256_bytes(self.payload)


def frozen_protocol(path=CONFIG_PATH):
    return FrozenProtocol(canonical_json_bytes(json.loads(Path(path).read_bytes())))
