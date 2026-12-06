#!/usr/bin/env python3
"""Inspect only the fixed public checkpoint with restricted weights-only loading."""
import argparse
import hashlib
import json
from pathlib import Path
import time

EXPECTED = 'f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    source, out = Path(a.checkpoint), Path(a.out)
    if out.exists() or source.stat().st_size != 88291785 or sha(source) != EXPECTED:
        raise ValueError('Fresh output and fixed checkpoint required')
    started = time.perf_counter()
    import torch
    torch.set_num_threads(4)
    state = torch.load(str(source), map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError('Expected a flat string-to-tensor state; no wrapper guessing or unsafe fallback')
    fields = {}
    for k, v in state.items():
        if not bool(torch.isfinite(v).all()):
            raise ValueError('Nonfinite checkpoint tensor: ' + k)
        fields[k] = dict(shape=list(v.shape), dtype=str(v.dtype), numel=v.numel(),
                         sha256=hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest())
    record = dict(checkpoint_sha256=EXPECTED, bytes=source.stat().st_size, upstream_sha256_verified=False,
                  sha256_provenance='computed_only', weights_only=True, flat_state=True,
                  tensor_count=len(fields), total_elements=sum(v['numel'] for v in fields.values()),
                  tensors=fields, torch=str(torch.__version__), elapsed_seconds=time.perf_counter()-started,
                  model_imported=False, source_package_imported=False, gpu_used=False)
    if sha(source) != EXPECTED:
        raise ValueError('Checkpoint changed during inspect')
    with out.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in record.items() if k != 'tensors'}), flush=True)


if __name__ == '__main__':
    main()
