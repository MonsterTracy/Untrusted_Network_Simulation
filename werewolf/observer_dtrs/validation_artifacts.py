"""旧 D2 封存记录的版本和规范摘要。"""

from werewolf.artifact_io import canonical_json_bytes, sha256_bytes

VERSION = 'observer_dtrs_nested_validation_v1'


def digest(value):
    return sha256_bytes(canonical_json_bytes(value))
