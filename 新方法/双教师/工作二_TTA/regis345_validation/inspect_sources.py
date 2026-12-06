#!/usr/bin/env python3
"""Inspect three audited full checkpoints on CPU and freeze their source identities."""
import ast
import hashlib
import json
from pathlib import Path
import torch

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_regis345_validation_20261108'
EXP = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200')
DATA = Path('/datasets/public/ScanNet200')
PROTOCOL_SHA = '05b0bd96bf71bc04be2333f4837d7c19211b94039a962ea6c5a493c64d5cc5e7'
FACTS = {
    3: ('20260902', 'cd27f08a182af091680fd78895fac8d8b81f26b7cea3ec4b0d78dfe964df9bba',
        '449454b8ad38c89672d8468c29ce0c7e81c077b6c4a183490ed542cbbf8fc889',
        '4a0875787e2d9c694faa2990c64847dd3d946f224f62495855c8318e352af15d'),
    4: ('20260828', '79981f3723bc8837f35bbf0d5b6040c6fad5ce4a3affaf17e83b6534416b764a',
        '6c9ea485c74be5a61e40f6ea1d3674f6c5c2cdc6c822c5090572cf192d0939c9',
        'b510b2af255e97a67af1a7c116651c08055be882f65ec618bd072b6b0ac4bd3a'),
    5: ('20260828', 'dd9af390c49fb2f5c2ecd00921bbd69f6bdbe8ce88f84d47675052161ce198f2',
        'a683fbd57d5d0bf018d905cdd23055babcc86c2917ad0d7d95ba4e2a4dc4d20b',
        '67ad47f71c464ca4020a6614cf879f3ce2915fe755e7ced2da0fdd09961a43ed'),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def assignments(path):
    found = {}
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = node.value
    return found


def main():
    out = ROOT / 'source_v1/source_ledger.json'
    need(not out.exists(), 'fresh source ledger required')
    need(sha(ROOT / 'protocol_v1.md') == PROTOCOL_SHA, 'fixed protocol differs')
    reference_config = BASE / 'work2_regis2_validation_20261108/source_v1/cfg_regis2.py'
    need(sha(reference_config) == '486971357b5a3620d8d70c171281cbaea5144fcc5575cd2e26b717883b378554',
         'reference structure config differs')
    reference = assignments(reference_config)
    result = dict(schema_version=1, dataset='ScanNet200', data_root=str(DATA), source_root=str(BASE.parent),
                  protocol_sha256=PROTOCOL_SHA, registrations={})
    for regis, (date, checkpoint_sha, config_sha, registration_sha) in FACTS.items():
        experiment = EXP / ('dualteach_f2_anchor_v2a12_k5_regis{}_{}'.format(regis, date))
        original = experiment / 'config.py'
        config = ROOT / 'source_v1' / ('cfg_regis{}.py'.format(regis))
        checkpoint_path = experiment / 'model' / ('regis{}_model_last.pth'.format(regis))
        registration_path = DATA / ('sc200_regis_5_{}.txt'.format(regis * 10))
        for path, digest in ((original, config_sha), (checkpoint_path, checkpoint_sha),
                             (registration_path, registration_sha)):
            need(sha(path) == digest, 'audited source differs: ' + str(path))
        need(not config.exists(), 'fresh controlled config required')
        with config.open('xb') as stream:
            stream.write(original.read_bytes())
        need(sha(config) == config_sha, 'controlled config bytes differ')
        nodes = assignments(config)
        need(ast.literal_eval(nodes['regis_train_list']) == ['regis{}'.format(regis)]
             and ast.literal_eval(nodes['k_shot']) == 5
             and ast.dump(nodes['model'], include_attributes=False) == ast.dump(reference['model'], include_attributes=False),
             'model structure or shot/registration differs')
        checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
        original_state = checkpoint['state_dict']
        state = {name[7:] if name.startswith('module.') else name: tensor for name, tensor in original_state.items()}
        need(len(state) == len(original_state), 'duplicate checkpoint names')
        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(json_sha([name, str(tensor.dtype), list(tensor.shape)]).encode('ascii'))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        entry = dict(regis=regis, shot=5, registration_seed=regis * 10, config_path=str(config),
            config_sha256=config_sha, original_config_path=str(original), checkpoint_path=str(checkpoint_path),
            checkpoint_sha256=checkpoint_sha, model_state_sha256=digest.hexdigest(), model_state_tensor_count=len(state),
            registration_path=str(registration_path), registration_sha256=registration_sha)
        result['registrations'][str(regis)] = entry
        need(sha(checkpoint_path) == checkpoint_sha and sha(config) == config_sha
             and sha(registration_path) == registration_sha, 'source changed during inspection')
        print(json.dumps(dict(**entry, source_model_forward_executed=False, query_labels_read=False), ensure_ascii=False), flush=True)
        del state, original_state, checkpoint
    need(sha(ROOT / 'protocol_v1.md') == PROTOCOL_SHA, 'protocol changed during inspection')
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(source_ledger=str(out), source_ledger_sha256=sha(out), device='cpu',
                          source_model_forward_executed=False, query_labels_read=False,
                          support_point_labels_read=False, source_model_update_count=0)), flush=True)


if __name__ == '__main__':
    main()
