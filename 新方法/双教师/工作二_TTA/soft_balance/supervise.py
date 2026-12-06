#!/usr/bin/env python3
"""Reuse the sealed read-only watcher with soft-frequency experiment labels."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_soft_balance_20261107'
REFERENCE_SHA = '3d3d4cc95e8ba96e480fe6d86b6dcbae87fea28115c831116cba2ad48360f01a'


def main():
    local = Path(__file__).resolve().parent.parent / 'norm_graph/supervise.py'
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_graph_20261107/supervision_v1/supervise.py')
    path = local if local.is_file() else remote
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed read-only supervisor changed')
    spec = importlib.util.spec_from_file_location('_soft_balance_supervision', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    original = module.probe

    def probe(mode, attempt):
        result = original(mode, attempt)
        result['phase'] = {'weights': '源场景软权重统计', 'weight_build': '源场景软权重统计',
                           'probability_save': '保存五支完整概率', 'state_check': '核对参数更新范围',
                           'scene_saved': '五支场景预测封存'}.get(result['phase'], result['phase'])
        result['branch'] = {'entropy_full': '原熵完整步长', 'entropy_half': '原熵半步长',
                            'soft_balance': '源软占比重权'}.get(result['branch'], result['branch'])
        return result

    module.probe = probe
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
