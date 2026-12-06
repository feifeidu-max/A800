#!/usr/bin/env python3
"""Reuse the sealed read-only watcher for marginal-entropy experiment progress."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_memo_adaptation_20261107'
REFERENCE_SHA = '3d3d4cc95e8ba96e480fe6d86b6dcbae87fea28115c831116cba2ad48360f01a'


def main():
    local = Path(__file__).resolve().parent.parent / 'norm_graph/supervise.py'
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_norm_graph_20261107/supervision_v1/supervise.py')
    path = local if local.is_file() else remote
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed read-only supervisor changed')
    spec = importlib.util.spec_from_file_location('_memo_adaptation_supervision', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    original = module.probe

    def probe(mode, attempt):
        result = original(mode, attempt)
        result['phase'] = {'view_prepare': '准备独立旋转视图', 'view_statistics': '统计视图原点概率',
                           'stat': '视图统计前向', 'view_stats': '统计视图原点概率', 'stat_forward': '视图统计前向',
                           'vjp_forward': '重放视图片段', 'vjp_backward': '多视图梯度累积',
                           'vjp_replay': '重放视图梯度', 'replay': '重放视图梯度',
                           'probability_save': '保存七支完整概率', 'state_check': '核对参数更新范围',
                           'scene_saved': '七支场景预测封存'}.get(result['phase'], result['phase'])
        labels = {'entropy_half': '原熵半步长', 'rotate_vote': '旋转视图投票',
                  'mean_entropy': '双视图平均熵', 'marginal_entropy': '双视图边际熵',
                  'repeat_marginal': '重复零度边际熵', 'view0': '零度源视图',
                  'repeat0': '重复零度视图', 'rotate90': '九十度视图'}
        if result['branch']:
            result['branch'] = '/'.join(labels.get(part, part) for part in result['branch'].split('/'))
        return result

    def fetch(mode, attempt):
        command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v2/supervise.py probe --mode ' + mode + ' --attempt ' + str(attempt)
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
