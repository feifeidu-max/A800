#!/usr/bin/env python3
"""Reuse the sealed read-only watcher for reliable entropy and SAM progress."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_sar_adaptation_20261107'
REFERENCE_SHA = '3d3d4cc95e8ba96e480fe6d86b6dcbae87fea28115c831116cba2ad48360f01a'


def main():
    local = Path(__file__).resolve().parent.parent / 'norm_graph/supervise.py'
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_graph_20261107/supervision_v1/supervise.py')
    path = local if local.is_file() else remote
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed read-only supervisor changed')
    spec = importlib.util.spec_from_file_location('_sar_adaptation_supervision', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    original = module.probe

    def probe(mode, attempt):
        result = original(mode, attempt)
        result['phase'] = {
            'stat': '可靠访问统计', 'stat1': '首次可靠访问统计',
            'stat2': '扰动后可靠访问统计', 'stat_forward': '可靠访问统计前向',
            'reliable_statistics': '可靠访问统计', 'replay': '重放固定访问梯度',
            'replay_forward': '重放片段前向', 'replay_backward': '累积整场景梯度',
            'perturb': '构造SAM参数扰动', 'restore_perturb': '恢复扰动前参数',
            'probability_save': '保存七支完整概率', 'state_check': '核对参数更新范围',
            'scene_saved': '七支场景预测封存', 'scratch_cleanup': '清理本场景重放缓存',
        }.get(result['phase'], result['phase'])
        labels = {
            'source': '独立源预测', 'zero_update': '零更新对照',
            'adam_half': '原熵Adam半步长', 'sgd_entropy': '普通SGD熵',
            'reliable_entropy': '仅可靠熵', 'sam_entropy': '仅SAM邻域更新',
            'sar': '可靠熵与SAM联合', 'source_stat': '首次可靠统计',
            'stat1': '首次可靠统计', 'stat2': '二次可靠统计',
        }
        if result['branch']:
            result['branch'] = '/'.join(labels.get(part, part) for part in result['branch'].split('/'))
        return result

    def fetch(mode, attempt):
        command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --mode ' + mode + ' --attempt ' + str(attempt)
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
