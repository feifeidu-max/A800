#!/usr/bin/env python3
"""Reuse the sealed stage watcher for positive score calibration."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_calibration_20261108'
REFERENCE_SHA = 'fbf0cbc99cc4290b562103f8bd656fab9172bd3ba1244ff4dc565cac518f77ec'


def main():
    local = Path(__file__).resolve().parent.parent / 'frozen_cache/supervise.py'
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_frozen_cache_20261108/supervision_v1/supervise.py')
    path = local if local.is_file() else remote
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed read-only supervisor changed')
    spec = importlib.util.spec_from_file_location('_score_calibration_supervision', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    original = module.probe

    def probe(stage, attempt):
        result = original(stage, attempt)
        result['phase'] = {
            'prepare_support': '读取已有留房间分数', 'select': '拟合正温度与融合选择',
            'calibrate': '拟合共享正温度', 'temperature': '拟合共享正温度',
            'fit': '拟合选中全支持分类器', 'final_fit': '拟合选中全支持分类器',
            'score': '计算冻结分类器分数', 'mix': '融合校准后概率',
        }.get(result['phase'], result['phase'])
        result['branch'] = {
            'linear': '线性判别器校准', 'random_linear': '随机线性判别器校准',
            'random_relu': '随机ReLU判别器校准', 'zero_update': '零强度对照',
        }.get(result['branch'], result['branch'])
        return result

    def fetch(stage, attempt):
        command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --stage ' + stage + ' --attempt ' + str(attempt)
        try:
            result = module.subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                           capture_output=True, text=True, encoding='utf-8', timeout=45)
            return module.json.loads(result.stdout) if result.returncode == 0 else None
        except (OSError, ValueError, module.subprocess.SubprocessError):
            return None

    module.probe = probe
    module.fetch = fetch
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
