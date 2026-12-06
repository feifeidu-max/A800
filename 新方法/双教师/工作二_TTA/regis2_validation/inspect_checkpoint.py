#!/usr/bin/env python3
"""Hash the complete second-registration checkpoint on CPU, without prediction."""
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis2_validation_20261108')
WEIGHT = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis2_20260828/model/regis2_model_last.pth')
EXPECTED = 'abfc4f6a84ee39501bc0ac70044487512f9167525955bd5add4c6984e6bfce65'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def main():
    out = ROOT / 'source_checkpoint_identity.json'
    if out.exists():
        raise ValueError('fresh source identity required')
    if sha(WEIGHT) != EXPECTED:
        raise ValueError('registration-two checkpoint differs from audited source')
    checkpoint = torch.load(str(WEIGHT), map_location='cpu')
    original = checkpoint['state_dict']
    state = {name[7:] if name.startswith('module.') else name: value for name, value in original.items()}
    if len(state) != len(original):
        raise ValueError('duplicate checkpoint state names')
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(json_sha([name, str(tensor.dtype), list(tensor.shape)]).encode('ascii'))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    result = dict(checkpoint=str(WEIGHT), checkpoint_sha256=EXPECTED, model_state_sha256=digest.hexdigest(),
                  model_state_tensor_count=len(state), registration=2, shot=5, device='cpu',
                  source_model_forward_executed=False, query_labels_read=False,
                  support_point_labels_read=False, source_model_updated=False)
    if sha(WEIGHT) != EXPECTED:
        raise ValueError('checkpoint changed during CPU inspection')
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
