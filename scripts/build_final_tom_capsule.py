"""封装冻结 ToM；Epoch 35 可在固定真实 PRE 上另行核对原生推理。"""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from werewolf.observer_dtrs.final_tom_capsule_build import compile_capsule


def verify_epoch35(checkpoint, temporal, capsule, capsule_digest, publication):
    import torch

    from werewolf.artifact_io import open_artifact_envelope, read_artifact_file
    from werewolf.development_publication import (
        DEVELOPMENT_PUBLICATION_ARTIFACT_TYPE, DEVELOPMENT_PUBLICATION_SCHEMA_VERSION, open_role_sidecar,
    )
    from werewolf.observer_dtrs.epoch35_capsule import Epoch35CapsulePredictor, TRAINED_MAX_DAY
    from werewolf.observer_dtrs.final_tom_capsule import encode_public_pre, public_contract
    from werewolf.tom.dataset import ExperimentCapacity, tensorize_public_pre
    from werewolf.tom.development_input import open_development_input
    from werewolf.tom.makto import load_epoch35_model

    publication_digest = "396ea0fa3f3f03dd1dfce8b25c0162ca489b992321d0c9e6f772eb2b0c4a2acd"
    envelope = open_artifact_envelope(publication, expected_artifact_type=DEVELOPMENT_PUBLICATION_ARTIFACT_TYPE,
                                      expected_schema_version=DEVELOPMENT_PUBLICATION_SCHEMA_VERSION)
    if envelope.manifest_digest != publication_digest:
        raise ValueError("Epoch 35 verification requires the frozen independent Development publication")
    folds = json.loads(read_artifact_file(envelope, "public/development_fold_manifest.json"))["folds"]
    held = next(fold["held_out_games"] for fold in folds if fold["fold_index"] == 4)
    game_ids = sorted(m["game_id"] for m in held)[:12]
    batch = open_development_input(publication, expected_publication_digest=publication_digest, game_ids=game_ids)
    teams = {game.game_id: {seat for seat, role in game.role_assignment if role == "Werewolf"}
             for game in open_role_sidecar(batch).games}
    pres = sorted((pre for game in batch.public_view.games for pre in game.authoritative_pre_prefixes
                   if pre.current_speaker in teams[game.game_id]
                   and pre.public_temporal_state.phase.value in ("discussion", "pk_discussion")
                   and pre.public_temporal_state.day <= TRAINED_MAX_DAY),
                  key=lambda pre: (pre.game_id, pre.step_index))
    phases = ("discussion", "pk_discussion")
    selected = [next((pre for pre in pres if pre.public_temporal_state.phase.value == phase), None)
                for phase in phases]
    if None in selected:
        raise ValueError("predeclared Fold 4 verification subset lacks a required speech phase")
    selected.append(max(pres, key=lambda pre: encode_public_pre(pre)[0].token_count))
    torch.set_num_threads(1)
    native = load_epoch35_model(checkpoint, temporal)
    predictor = Epoch35CapsulePredictor(capsule, expected_manifest_digest=capsule_digest)
    records = []
    with torch.inference_mode():
        for pre in selected:
            native_plan, tensors = tensorize_public_pre(pre, ExperimentCapacity(1024))
            capsule_plan, encoded = encode_public_pre(pre)
            native_inputs = {name: value.unsqueeze(0) for name, value in tensors.kwargs().items()}
            if native_plan != capsule_plan or native_inputs.keys() != encoded.keys() or not all(
                    torch.equal(value, encoded[name]) for name, value in native_inputs.items()):
                raise ValueError(f"PRE tensor mismatch: {pre.boundary_id}")
            reference = native(**native_inputs)[0].exp().cpu()
            actual = torch.tensor(predictor.predict(pre).probabilities)
            error = (actual - reference).abs()
            if not torch.allclose(actual, reference, atol=1e-6, rtol=0):
                raise ValueError(f"PRE Q mismatch: {pre.boundary_id}, max_abs_error={error.max().item()}")
            seats = public_contract()["seats"]
            dead = [i for i, player in enumerate(seats) if player not in pre.alive_observer_ids]
            records.append({"game_id": pre.game_id, "boundary_id": pre.boundary_id,
                            "prefix_digest": pre.prefix_digest, "phase": pre.public_temporal_state.phase.value,
                            "day": pre.public_temporal_state.day, "tokens": native_plan.token_count,
                            "exact_q": torch.equal(actual, reference), "max_abs_error": error.max().item(),
                            "mean_abs_error": error.mean().item(),
                            "dead_seats": [seats[i] for i in dead],
                            "dead_target_mass_by_observer": actual[:, dead].sum(dim=1).tolist(),
                            "max_row_sum_error": (actual.sum(dim=1) - 1).abs().max().item()})
    return {"status": "VERIFIED_ON_FIXED_PRE", "runtime": predictor.identity,
            "publication_digest": publication_digest, "atol": 1e-6, "rtol": 0,
            "absolute_seats": public_contract()["seats"], "exact_input_tensors": 7, "pres": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fit', type=Path)
    mode.add_argument('--epoch35-checkpoint', type=Path)
    parser.add_argument('--audit', type=Path, help='Previously accepted chain-files evidence')
    parser.add_argument('--audit-sha256', help='Externally saved SHA-256 of exact evidence file bytes')
    parser.add_argument('--output', type=Path, help='New external capsule directory; existing parent')
    parser.add_argument('--temporal', type=Path)
    parser.add_argument('--verify-publication', type=Path)
    parser.add_argument('--capsule', type=Path)
    parser.add_argument('--capsule-digest')
    args = parser.parse_args()
    if args.epoch35_checkpoint:
        if not args.temporal or args.audit or args.audit_sha256:
            parser.error("Epoch 35 requires --temporal and uses the pinned synthetic checkpoint")
        if args.verify_publication:
            if not args.capsule or not args.capsule_digest or args.output:
                parser.error("verification requires --capsule and --capsule-digest instead of --output")
            print(json.dumps(verify_epoch35(args.epoch35_checkpoint, args.temporal, args.capsule,
                                          args.capsule_digest, args.verify_publication)))
        else:
            if not args.output or args.capsule or args.capsule_digest:
                parser.error("Epoch 35 compilation requires --output")
            from werewolf.observer_dtrs.epoch35_capsule import compile_epoch35_capsule

            artifact = compile_epoch35_capsule(args.epoch35_checkpoint, args.temporal, args.output)
            print(json.dumps({"status": "PUBLISHED", **artifact.manifest}))
        return 0
    if not all((args.audit, args.audit_sha256, args.output)) or any(
            (args.temporal, args.verify_publication, args.capsule, args.capsule_digest)):
        parser.error("legacy compilation requires --fit --audit --audit-sha256 --output")
    try:
        artifact = compile_capsule(args.fit, args.output, audit_path=args.audit,
                                   expected_audit_raw_sha256=args.audit_sha256)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError):
        print(json.dumps({'status': 'FAILED', 'reason': 'invalid_source_or_output_no_fallback'}))
        return 2
    print(json.dumps({'status': 'PUBLISHED_NOT_QUALIFIED', 'manifest_digest': artifact.manifest_digest,
                      'scope': artifact.manifest['scope']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
