#!/usr/bin/env python3
"""Count actual SC200 label differences using frozen predictions, without GT."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np


HISTORICAL_SEAL = '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12'
FROZEN_INPUTS = '8363b43340e5323a2ec641dbf78ba3430e14583053b8264b98ee004bacf3ae43'
SCENE = re.compile(r'scene[0-9]{4}_[0-9]{2}')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def bound(path, expected, max_bytes):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= max_bytes, f'invalid file: {path.name}')
    blob = path.read_bytes()
    require(sha(blob) == expected, f'file digest mismatch: {path.name}')
    return blob


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--historical', type=Path, required=True)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--prediction-copy', type=Path, required=True)
    cli.add_argument('--seal-sha256', required=True)
    cli.add_argument('--out', type=Path, required=True)
    a = cli.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and not a.out.exists(), 'isolation and fresh output required')
    hist = json.loads(bound(a.historical / 'prediction_seal.json', HISTORICAL_SEAL, 4*1024**2))
    manifest = json.loads(bound(a.manifest, FROZEN_INPUTS, 2*1024**2))
    current = json.loads(bound(a.prediction_copy / 'prediction_seal.json', a.seal_sha256, 4*1024**2))
    require(hist['query_labels_read'] is current['query_labels_read'] is False and
            hist['status'] == current['status'] == 'sealed' and hist['seed'] == current['seed'] == 20261106 and
            current['schema'] == 'hcis_fold_sc200_prediction_seal_v1' and current['manifest_sha256'] == FROZEN_INPUTS,
            'seals not comparable')
    old_rows, new_rows, plan = hist['scene_predictions'], current['rows'], manifest['scenes']
    require(len(old_rows) == len(new_rows) == len(plan) == 312, 'incomplete 312-scene seal')
    result = []
    linear_index = hist['branches'].index('linear')
    for rep, observed, locked in zip(old_rows, new_rows, plan):
        scene, n = locked['scene'], locked['points']
        require(SCENE.fullmatch(scene) and (rep['scene'], rep['points']) == (observed['scene'], observed['points']) ==
                (scene, n), 'scene point order differs')
        reference_label_sha = manifest['references'][scene]['labels']['fp64']
        equal_by_digest = observed['sha256'] == reference_label_sha
        require(observed['archived_sgca_label_equal'] is equal_by_digest, 'seal parity field inconsistent')
        flips = 0
        if not equal_by_digest:
            name = f'predictions_{scene}.npz'
            require(rep['paths']['prediction'] == name and rep['sha256']['prediction'] == hist['files'][name],
                    'historical seal member mismatch')
            prior = bound(a.historical / name, hist['files'][name], 64*1024**2)
            with np.load(io.BytesIO(prior), allow_pickle=False) as z:
                require(str(z['scene']) == scene and tuple(z['branches']) == tuple(hist['branches']) and
                        np.array_equal(z['point_id'], np.arange(n, dtype=np.int64)), 'historical original-row alignment')
                ref = z['pred'][linear_index]
            require(ref.shape == (n,) and ref.dtype == np.uint8 and sha(ref) == reference_label_sha,
                    'old SGCA labels do not match pinned manifest')
            measured = bound(a.prediction_copy / 'predictions' / (scene + '.bin'), observed['sha256'], n)
            new = np.frombuffer(measured, dtype=np.uint8)
            require(new.shape == ref.shape and new.max() < 57, 'altered prediction axis')
            flips = int(np.count_nonzero(ref != new))
            require(flips > 0, 'hash differed but no flips found')
        result.append(dict(scene=scene, points=n, flipped_points=flips, exact_hash_match=equal_by_digest))
    points = sum(row['points'] for row in result)
    require(points == 49540568, 'unexpected aggregate point count')
    changed = sum(row['flipped_points'] for row in result)
    with a.out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(dict(schema='hcis_fold_archive_raw_label_agreement_v1', complete=True, points=points,
                       flipped_points=changed, label_agreement=1 - changed / points, scenes=result,
                       query_labels_read=False, prediction_seal=a.seal_sha256, historical_seal=HISTORICAL_SEAL),
                  stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'{changed} changed labels of {points} original-order points; no GT opened')


if __name__ == '__main__':
    main()
