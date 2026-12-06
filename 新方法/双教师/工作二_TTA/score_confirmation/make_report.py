#!/usr/bin/env python3
"""Generate the fixed 24-room report from local sealed results only."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / '实验记录' / '20261108_score_confirmation'
FULL_FETCH = RECORD / 'full_attempt1_fetch3'
EVAL_FETCH = RECORD / 'evaluate_attempt1_fetch3'
FULL = FULL_FETCH / 'artifacts'
EVAL = EVAL_FETCH / 'artifacts'
REPORT = RECORD / '二十四房间固定参数确认报告.md'
PRED_SHA = '2803eed8dbd2f05b7faf26f29e751eca81aaee366bdefad45711fd366e82913e'
EVAL_SHA = '19b7b38f644c867aec087e3f591a10d4281e542ead8217de125c483f72c4a05b'
SELECT_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
OLD_SHA = '4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc'
SCENES = ('scene0086_00', 'scene0088_00', 'scene0095_00', 'scene0100_00',
          'scene0131_00', 'scene0139_00', 'scene0144_00', 'scene0146_00',
          'scene0149_00', 'scene0153_00', 'scene0164_00', 'scene0169_00',
          'scene0187_00', 'scene0193_00', 'scene0196_00', 'scene0203_00',
          'scene0207_00', 'scene0208_00', 'scene0217_00', 'scene0221_00',
          'scene0222_00', 'scene0231_00', 'scene0246_00', 'scene0249_00')
BRANCHES = ('source', 'zero_update', 'linear', 'random_linear', 'random_relu')
VARIANTS = BRANCHES[2:]
PARAMS = {
    'linear': {'lambda_rel': 0.01, 'temperature': 0.06221638386260307, 'alpha': 0.4},
    'random_linear': {'lambda_rel': 0.01, 'temperature': 0.06385877547138814, 'alpha': 0.4},
    'random_relu': {'lambda_rel': 0.01, 'temperature': 0.07846672632080011, 'alpha': 0.2},
}
CLASS_ZH = (
    '冰箱', '书桌', '窗帘', '书架', '床', '桌子', '窗户', '柜子', '门', '椅子', '地板', '墙',
    '垃圾桶', '天花板', '门框', '物体', '搁架', '水槽', '画', '背包', '沙发', '箱子', '枕头',
    '暖气片', '镜子', '白板', '灯', '马桶', '书', '显示器', '毛巾', '电视', '衣物', '茶几',
    '办公椅', '床头柜', '包', '梳妆柜', '卫生纸', '回收桶', '厨房橱柜', '浴缸', '电话', '植物',
    '凳子', '键盘', '鞋', '夹克', '浴帘', '扶手椅', '微波炉', '电脑主机', '浴室盥洗柜',
    '厨房台面', '淋浴间墙面', '纸巾分配器', '文件柜')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_members(directory, seal, expected, absent=()):
    files, missing = seal['files'], set(absent)
    need(set(files) == expected and missing <= expected, 'sealed inventory: ' + str(directory))
    for name, digest in files.items():
        need(Path(name).name == name and isinstance(digest, str) and len(digest) == 64,
             'invalid member name or digest: ' + name)
        path = directory / name
        if name in missing:
            need(not path.exists(), 'unexpected local probability: ' + name)
        else:
            need(path.is_file() and not path.is_symlink() and sha(path) == digest,
                 'missing member or SHA mismatch: ' + str(path))
    return len(files) - len(missing)


def verify_seals(ps, es):
    need(sha(FULL / 'prediction_seal.json') == PRED_SHA and ps['schema_version'] == 1
         and ps['status'] == 'sealed' and ps['stage'] == 'full', 'prediction seal')
    need(sha(EVAL / 'evaluation_seal.json') == EVAL_SHA and es['schema_version'] == 1
         and es['status'] == 'sealed' and es['stage'] == 'score_confirmation_dev24', 'evaluation seal')
    need(tuple(ps['branches']) == BRANCHES and tuple(r['scene'] for r in ps['scene_predictions']) == SCENES,
         'prediction axes')
    need(ps['inputs'] == es['prediction_inputs'] and es['prediction_seal_sha256'] == PRED_SHA
         and ps['inputs']['source_calibration_selection'] == es['selection_seal_sha256'] == SELECT_SHA
         and ps['inputs']['old_score_selection'] == es['score_selection_seal_sha256'] == OLD_SHA,
         'cross-stage seal identities')
    full_files = {'cost.json', 'input_identity.json', 'runtime.json'}
    full_files |= {prefix + scene + suffix for scene in SCENES for prefix, suffix in (
        ('checks_', '.json'), ('predictions_', '.npz'), ('sample_', '.npz'), ('probabilities_', '.npz'))}
    missing = {'probabilities_' + scene + '.npz' for scene in SCENES}
    count = (verify_members(FULL, ps, full_files, missing),
             verify_members(EVAL, es, {'evaluation.json', 'confusion.npz'}))
    need(count == (75, 2), 'local sealed counts')
    return count


def metrics(cm):
    target, intersection = cm.sum(axis=1), np.diag(cm)
    union = target + cm.sum(axis=0) - intersection
    iou = np.zeros(57, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union > 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    points = int(target.sum())
    return dict(base_iou=100 * base, novel_iou=100 * novel,
                hm=100 * (2 * base * novel / (base + novel) if base + novel else 0.),
                mean_iou=100 * float(iou.mean()),
                accuracy=100 * int(intersection.sum()) / points if points else None,
                target=target, union=union, intersection=intersection, iou=100 * iou)


def calculate(evaluation):
    with np.load(EVAL / 'confusion.npz', allow_pickle=False) as z:
        need(set(z.files) == {'scene_confusion', 'confusion', 'scenes', 'branches'}, 'CM inventory')
        scene_cm, total = z['scene_confusion'], z['confusion']
        need(scene_cm.shape == (24, 5, 57, 57) and total.shape == (5, 57, 57)
             and scene_cm.dtype == total.dtype == np.int64 and np.all(scene_cm >= 0)
             and np.array_equal(scene_cm.sum(axis=0), total)
             and tuple(z['scenes']) == SCENES and tuple(z['branches']) == BRANCHES, 'CM identity')
        scene_cm, total = scene_cm.copy(), total.copy()
    need(evaluation['scenes'] == list(SCENES) and evaluation['branches'] == list(BRANCHES)
         and evaluation['zero_union_policy'] == 'zero_iou_in_all_class_macro'
         and len(evaluation['class_names']) == len(CLASS_ZH) == 57, 'evaluation conventions')
    need(all(np.array_equal(c.sum(axis=1), total[0].sum(axis=1)) for c in total), 'target counts differ')
    aggregate = {b: metrics(total[i]) for i, b in enumerate(BRANCHES)}
    room = {s: {b: metrics(scene_cm[j, i]) for i, b in enumerate(BRANCHES)}
            for j, s in enumerate(SCENES)}
    loo = {s: {b: metrics(total[i] - scene_cm[j, i]) for i, b in enumerate(BRANCHES)}
           for j, s in enumerate(SCENES)}
    max_error = 0.
    for scene in (None,) + SCENES:
        computed = aggregate if scene is None else room[scene]
        saved = evaluation['aggregate'] if scene is None else evaluation['per_scene'][scene]['branches']
        for b in BRANCHES:
            actual, reference = computed[b], saved[b]['metrics']
            for key in ('base_iou', 'novel_iou', 'hm', 'mean_iou', 'accuracy'):
                if actual[key] is None:
                    need(reference[key] is None, 'empty accuracy')
                else:
                    difference = abs(actual[key] - reference[key])
                    need(np.isfinite(difference) and difference <= 1e-9, str(scene) + b + key)
                    max_error = max(max_error, difference)
            for key in ('target', 'union', 'intersection'):
                need(np.array_equal(actual[key], reference[key]), str(scene) + b + key)
            need(np.allclose(actual['iou'], reference['iou'], rtol=0, atol=1e-9), str(scene) + b + 'iou')
    return total, aggregate, room, loo, max_error


def generate():
    need(not REPORT.exists(), 'report already exists; refusing overwrite')
    ps, es = load(FULL / 'prediction_seal.json'), load(EVAL / 'evaluation_seal.json')
    full_count, eval_count = verify_seals(ps, es)
    full_summary, eval_summary = load(FULL / 'summary.json'), load(EVAL / 'summary.json')
    evaluation, cost = load(EVAL / 'evaluation.json'), load(FULL / 'cost.json')
    downloads = (load(FULL_FETCH / 'download.json'), load(EVAL_FETCH / 'download.json'))
    need(sha(FULL / 'summary.json') == es['prediction_summary_sha256'] == evaluation['prediction_summary_sha256']
         and eval_summary['evaluation_seal_sha256'] == EVAL_SHA
         and evaluation['prediction_seal_sha256'] == PRED_SHA
         and evaluation['selection_seal_sha256'] == SELECT_SHA, 'summary linkage')
    need(all(x['status'] == 'completed' and x['completed'] is True for x in (full_summary, eval_summary))
         and full_summary['scene_count'] == eval_summary['scene_count'] == 24
         and full_summary['query_labels_read'] is False and eval_summary['query_labels_read'] is True,
         'summary stage metadata')
    need(downloads[0]['seal_sha256'] == PRED_SHA and downloads[0]['local_sealed_members_verified'] == 75
         and downloads[0]['remote_sealed_member_count'] == 99 and downloads[0]['full_probabilities_local'] is False
         and downloads[1]['seal_sha256'] == EVAL_SHA and downloads[1]['local_sealed_members_verified'] == 2,
         'download record consistency')
    need(evaluation['source_definition'] == 'sealed frozen complete dual-teacher student cache'
         and evaluation['historical_validation_exposure'] is True and evaluation['blind_test'] is False
         and evaluation['formal_eligible'] is False, 'source and exposure scope')
    need({v: {k: evaluation['selection']['variants'][v][k] for k in ('lambda_rel', 'temperature', 'alpha')}
          for v in VARIANTS} == PARAMS, 'fixed parameter metadata')
    total, agg, room, loo, max_error = calculate(evaluation)
    checks = [load(FULL / ('checks_' + scene + '.json')) for scene in SCENES]
    need(all(r['selection'] == PARAMS and r['invalid_feature_count'] == len(r['invalid_feature_rows'])
             for r in checks), 'scene metadata')
    changes = {}
    comparisons = [('linear', 'vs_source', 'source'), ('random_linear', 'vs_source', 'source'),
                   ('random_relu', 'vs_source', 'source'), ('random_relu', 'vs_linear', 'linear'),
                   ('random_relu', 'vs_random_linear', 'random_linear')]
    for current, comparison, reference in comparisons:
        transition = evaluation['aggregate'][current]['comparisons'][comparison]['transition']
        for field, value in transition.items():
            need(sum(evaluation['per_scene'][s]['branches'][current]['comparisons'][comparison]
                     ['transition'][field] for s in SCENES) == value, 'transition sum: ' + current + comparison + field)
        net = int(np.trace(total[BRANCHES.index(current)]) - np.trace(total[BRANCHES.index(reference)]))
        need(transition['corrected'] - transition['damaged'] == transition['net_corrected'] == net,
             'transition/CM net: ' + current + comparison)
        changes[(current, reference)] = transition
    count_points = sum(row['points'] for row in ps['scene_predictions'])
    target = total[0].sum(axis=1)
    valid, base_present, novel_present = int(target.sum()), int(np.count_nonzero(target[:12])), int(np.count_nonzero(target[12:]))
    coverage = evaluation['target_present']
    need((coverage['total_points'], coverage['evaluated_points'], coverage['ignored_points'],
          coverage['base_present_count'], coverage['novel_present_count']) ==
         (count_points, valid, count_points - valid, base_present, novel_present), 'coverage identity')
    need(len(cost['scenes']) == 24 and tuple(r['scene'] for r in cost['scenes']) == SCENES, 'cost scene identity')
    need(cost['fit_count'] == cost['closed_form_solve_count'] == cost['temperature_fit_count'] ==
         cost['source_model_update_count'] == 0, 'cost fixed-run counters')
    # All numbers below are derived only from the saved evaluation and confusion matrices.
    lines = []
    add = lines.append
    source, relu = agg['source'], agg['random_relu']
    delta_b = relu['base_iou'] - source['base_iou']
    delta_n = relu['novel_iou'] - source['novel_iou']
    delta_h = relu['hm'] - source['hm']
    control_delta = relu['hm'] - agg['random_linear']['hm']
    add('# 二十四房间固定参数确认报告')
    add('')
    add('## 一、结论与判据')
    add('')
    add(f"24 房间主臂 random_relu 相对真实冻结双教师 source，Base {delta_b:+.6f}、Novel {delta_n:+.6f}、HM {delta_h:+.6f} pp；"
        '满足既定相对源 HM ≥ +0.5 pp、Base ≥ −0.3 pp 两项参照。')
    add(f"但主臂 HM 相对本轮更强的 random_linear 控制为 {control_delta:+.6f} pp，"
        f"相对 linear 为 {relu['hm']-agg['linear']['hm']:+.6f} pp，均未达到既定的相对最强同资源控制至少 +0.3 pp。"
        '因此随机 ReLU 的额外贡献门未过；不能因相对源有增益就宣称 ReLU 额外贡献达标。')
    add('这些房间与原 12 选择房间不同，但已有历史图/RGB 评价暴露，不是盲测或正式成功。'
        '本次只从保存结果复算；未读取查询 GT、连接服务器、使用 GPU、加载模型、重跑 NLL、拟合或额外选参。'
        '原独立评价在全部预测封存后读取过查询标签，本次没有重新读取。')
    add('source 为第一工作完整双教师 5-shot regis1 最终学生冻结源的缓存；HOP3D 是继承架构/目录，不替换源权重。'
        '本次未读取或单独验证源 checkpoint 字节。')
    add('')
    add('## 二、固定参数与封存')
    add('')
    add('| 分支 | λ_rel | 温度 T（完整精度） | α |')
    add('|---|---:|---:|---:|')
    for v in VARIANTS:
        p = PARAMS[v]
        add(f"| {v} | {p['lambda_rel']:g} | {p['temperature']!r} | {p['alpha']:g} |")
    add('参数由先前支持开发阶段固定，24 房间没有重选；source 和 zero_update 为源及 α=0 工程控制。')
    add(f'- 本地 SHA-256：full 小成员 {full_count}/75，evaluate 成员 {eval_count}/2，均与封存清单一致；'
        '两份 seal 自身及跨阶段绑定、full summary 的摘要绑定一致。')
    add(f'- 预测 seal：`{PRED_SHA}`；评价 seal：`{EVAL_SHA}`；原支持选择 seal：`{SELECT_SHA}`。'
        '本次只核对绑定值，没有额外重新核验原支持选择的成员。')
    add('- full 封存清单共 99 个成员：75 个小成员在本地，24 个完整概率文件未在本地，0/24 SHA 验证。'
        '下载记录的远端成员数量是当时下载元数据，并非本次远端复查；完整概率内容、'
        'source/zero 全量字节相等及概率与预测全量一致性无法在本地独立复核。')
    add('- 两个 `download.json`、两个 `summary.json` 均非上述封存成员；full summary SHA 被 evaluation seal 绑定，'
        'evaluation summary 回指 evaluation seal，download 仅作未封存运行记录。')
    add('')
    add('## 三、累计与覆盖')
    add('')
    add('从 24×5 个已保存 57×57 混淆矩阵求和计算。前 12 类 Base、后 45 类 Novel 按类别宏平均 IoU，'
        'union=0 的 IoU 记 0，HM 为两个宏平均的调和均值；差值单位为百分点。'
        f'全部点 {count_points:,}，有效点 {valid:,}，忽略点 {count_points-valid:,}；'
        f'目标实际出现 Base {base_present}/12、Novel {novel_present}/45，共 {base_present+novel_present}/57 类。'
        '未出现目标的类仍按固定 union 口径处理，不从分母删除。')
    add(f'120 个房间分支和 5 个累计分支的 B/N/H、mIoU、准确率、各类 target/union/intersection/IoU '
        f'与封存评价记录一致，最大标量绝对差 {max_error:.3g}。')
    add('')
    add('| 分支 | Base | Novel | HM | mIoU | 准确率 | ΔBase 对源 | ΔNovel 对源 | ΔHM 对源 | ΔHM 对 random_linear |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for b in BRANCHES:
        m = agg[b]
        add(f"| {b} | {m['base_iou']:.6f} | {m['novel_iou']:.6f} | {m['hm']:.6f} | "
            f"{m['mean_iou']:.6f} | {m['accuracy']:.6f} | {m['base_iou']-source['base_iou']:+.6f} | "
            f"{m['novel_iou']-source['novel_iou']:+.6f} | {m['hm']-source['hm']:+.6f} | "
            f"{m['hm']-agg['random_linear']['hm']:+.6f} |")
    add('linear 与 random_linear 的固定参数本身也改善 HM，且均高于主臂；不能把全部增益归因于 ReLU。'
        '主臂在整体点准确率上可高于控制，但这不能替代预定 HM 贡献门。')
    add('')
    add('## 四、逐房间与留一房间')
    add('')
    add('每格为 Base / Novel / HM（%），仍使用固定 12+45 类和 union=0 计 0，不能与仅按该房间出现类别平均混淆。')
    add('')
    add('| 房间 | source | zero_update | linear | random_linear | random_relu | 主臂 ΔHM 对源 | 主臂 ΔHM 对随机线性 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    def triplet(m):
        return f"{m['base_iou']:.4f} / {m['novel_iou']:.4f} / {m['hm']:.4f}"
    for scene in SCENES:
        row = room[scene]
        add(f'| {scene} | ' + ' | '.join(triplet(row[b]) for b in BRANCHES)
            + f" | {row['random_relu']['hm']-row['source']['hm']:+.4f}"
            + f" | {row['random_relu']['hm']-row['random_linear']['hm']:+.4f} |")
    positive = sum(room[s]['random_relu']['hm'] > room[s]['source']['hm'] for s in SCENES)
    negative = sum(room[s]['random_relu']['hm'] < room[s]['source']['hm'] for s in SCENES)
    add(f'主臂对源逐房间 HM 正增量 {positive}/24、负增量 {negative}/24、相等 {24-positive-negative}/24。'
        '房间大小和类别覆盖不同，房间平均不能替代累计混淆矩阵得到的 HM。')
    add('')
    add('留一房间只从累计混淆矩阵减去该房间并重算，不涉及重训练或新的独立留出实验。')
    add('')
    add('| 排除房间 | source HM | zero HM | linear HM | random_linear HM | random_relu HM | 主臂 ΔHM 对源 | 主臂 ΔHM 对随机线性 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for scene in SCENES:
        row = loo[scene]
        add(f'| {scene} | ' + ' | '.join(f"{row[b]['hm']:.6f}" for b in BRANCHES)
            + f" | {row['random_relu']['hm']-row['source']['hm']:+.6f}"
            + f" | {row['random_relu']['hm']-row['random_linear']['hm']:+.6f} |")
    add('')
    add('## 五、逐类累计结果')
    add('')
    add('目标点数为对应类有效标签数；Δ正确数为主臂与源该类混淆矩阵对角线之差，'
        '不是可从边际矩阵单独还原的纠错或损伤数。类别英文标识对应原始保存映射。')
    add('')
    add('| 类别 | 组 | 目标点数 | source IoU | zero IoU | linear IoU | random_linear IoU | random_relu IoU | 主臂 ΔIoU 对源 | 主臂 Δ正确数 |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, name in enumerate(evaluation['class_names']):
        add(f"| {CLASS_ZH[i]}（{name}） | {'Base' if i < 12 else 'Novel'} | {int(source['target'][i]):,} | "
            + ' | '.join(f"{agg[b]['iou'][i]:.4f}" for b in BRANCHES)
            + f" | {relu['iou'][i]-source['iou'][i]:+.4f}"
            + f" | {int(relu['intersection'][i]-source['intersection'][i]):+d} |")
    add('')
    add('## 六、纠损与运行证据')
    add('')
    add('以下纠损是封存 evaluation.json 中原评价保存的逐点配对统计，不是本次读 GT 独立重做；'
        '各房间记录求和与累计记录一致，且“纠正−损伤”与混淆矩阵对角线净差一致。')
    add('')
    add('| 当前分支 | 对照 | 有效点改变 | 纠正 | 损伤 | 净正确变化 | 所有点改变（含忽略） |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for current, _, reference in comparisons:
        t = changes[(current, reference)]
        add(f"| {current} | {reference} | {t['changed']:,} | {t['corrected']:,} | {t['damaged']:,} | "
            f"{t['net_corrected']:+,} | {t['changed_all_points']:,} |")
    add('仅有各分支边际混淆矩阵无法独立分离逐点纠正和损伤；净正确数可以从对角线验证。')
    add('')
    add(f"24 份 checks 记录 source/zero 完整概率逐字节一致 {sum(r['source_zero_exact'] is True for r in checks)}/24，"
        f"argmax 一致 {sum(r['source_zero_argmax_equal'] is True for r in checks)}/24，"
        f"invalid feature 总数 {sum(r['invalid_feature_count'] for r in checks)}。这些是已保存运行证据，"
        '不是本地对缺失全量概率或输入特征的独立重验。α=0 按原规则保留 source 字节；正 α 允许源零列变正。')
    cpu_diffs = [float(r['cpu_gpu_score_max_abs'][v]) for r in checks for v in VARIANTS
                 if r['cpu_gpu_score_max_abs'][v] is not None]
    casts = [float(r['fp64_to_fp32_max_abs'][v]) for r in checks for v in VARIANTS]
    add(f"已保存 checks 中 CPU/GPU 首 16 原点有效子集分数差有 {len(cpu_diffs)}/72 条数值记录，"
        + (f'最大 {max(cpu_diffs):.3g}' if cpu_diffs else '没有数值记录')
        + f"；FP64 转 FP32 最大差 {max(casts):.3g}。这些不是本次 GPU 复算。")
    add('')
    add('## 七、费用与范围')
    add('')
    add(f"原预测 summary 耗时 {full_summary['elapsed_seconds']:.6f} 秒，原独立评价 summary 耗时 "
        f"{eval_summary['elapsed_seconds']:.6f} 秒；full cost 的封存前耗时 {cost['elapsed_before_seal_seconds']:.6f} 秒。"
        'summary 与 cost 口径有重叠，不能相加成单方法端到端成本。')
    add('| 已记录分项 | 24 房间合计（秒） |')
    add('|---|---:|')
    for branch in VARIANTS:
        for key in ('score_seconds', 'mix_seconds'):
            value = sum(float(row[branch][key]) for row in cost['scenes'])
            add(f'| {branch} {key} | {value:.6f} |')
    for key in ('query_read_seconds', 'save_seconds', 'scene_wall_seconds'):
        add(f"| {key} | {sum(float(row[key]) for row in cost['scenes']):.6f} |")
    add(f"full cost 记录本轮新增闭式解 {cost['closed_form_solve_count']}、温度拟合 {cost['temperature_fit_count']}、"
        f"源模型更新 {cost['source_model_update_count']}、源模型前向 {int(cost['source_model_forward_executed'])}；"
        f"复用旧岭解 {cost['reused_old_ridge_solves']}、校准岭解 {cost['reused_calibration_ridge_solves']}、"
        f"校准温度拟合 {cost['reused_calibration_temperature_fits']}。"
        '已有源提取、支持建库与历史选择成本未纳入本次运行，不是零成本；分项、场景墙钟和总墙钟可能相互包含。')
    add(f"原运行保存 GPU 峰值 allocated {cost['peak_allocated_bytes']:,} 字节、reserved {cost['peak_reserved_bytes']:,} 字节；"
        '二者不可相加，且并非本次调用 GPU。')
    add('')
    add('## 八、判断与下一步')
    add('')
    add('固定参数的成熟判别方法在这 24 个已有历史暴露的开发确认房间相对源仍有增益，值得进入下一阶段的'
        '完整双教师官方推理配方验证，继续比较同资源线性控制并计入完整单管线成本。'
        '但本次 random_relu 相对最强 random_linear 未达到既定贡献门，不能称 ReLU 额外贡献达标，'
        '也不能据此宣布正式双 seed、完整 312 房间或强控制已通过。')
    add('复算仅依赖本地 75/2 已封存成员及摘要、下载记录，不使用 24 份未下载全量概率；'
        '不改变已定门槛，不读取目标标签，不重新搜索或调整参数。')
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('verified local SHA: full 75/75; evaluate 2/2; full probabilities unavailable 24/24')
    print('CM max error %.17g; room positive %d/24; ReLU vs source HM %+.6f; vs random linear %+.6f' %
          (max_error, positive, delta_h, control_delta))
    print('report:', REPORT)


if __name__ == '__main__':
    generate()
