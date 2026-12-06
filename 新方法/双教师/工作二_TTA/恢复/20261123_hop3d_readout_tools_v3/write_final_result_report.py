"""Create a concise Chinese result report using already verified paired summaries."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
EXP=BASE/'实验记录/20261123_hop3d_transfer'
comparison=json.loads((EXP/'双源模型配对结果_20261125.json').read_text(encoding='utf-8'))
summary=json.loads((EXP/'final_results_a1/reports/final_summary_a1/summary.json').read_text(encoding='utf-8'))
acceptance=json.loads((EXP/'final_acceptance_a1/reports/final_unified_acceptance_a1.json').read_text(encoding='utf-8'))
backup=json.loads((EXP/'final_artifact_archive_a1/receipt.json').read_text(encoding='utf-8'))
assert summary['status']=='complete' and summary['main_table']['official'] is True
assert acceptance['status']=='complete' and len(acceptance['sources'])==20
assert all(row['paired_metrics_and_confusions_verified'] for row in acceptance['sources'])
rows=comparison['rows'];cost=comparison['full_cost']
lines=[
'# HOP3D 读出迁移补实验：最终结果与统一验收',
'',
'交付日期：2026-11-25。全部正式推理在物理 GPU7 完成；不重新训练源模型。四设置各五注册、每注册两个固定推理 RNG，共40次完整查询和20次独立配对评价，全部完成。',
'',
'## 1. 结论',
'',
'**同一套支持集引导读出迁移到 HOP3D 复现权重后，四设置 HM 均提升，20/20 个注册的配对 ΔHM 为正；逐 RNG 的40对也全部为正。** 因而现有证据已支持“读出收益可以跨源模型／训练来源迁移”，收益不只出现在双教师学生上。',
'',
'这是两种训练来源、相近骨干和分割结构上的实验，不单独证明跨骨干或任意模型泛化。双教师训练论文目前是已投稿未发表；HOP3D使用实验室同协议复现权重，不写成作者公开发布的checkpoint。',
'',
'## 2. HOP3D：同次前向的配对主结果',
'',
'| 设置 | 本次源 HM | 加读出 HM | ΔHM（百分点） | 正增益注册 | 两RNG正增益对数 |',
'|---|---:|---:|---:|---:|---:|',
]
for row in rows:
    key=row['setting'];h=row['hop3d'];v=summary['main_table']['values'][key]
    positive_rng=sum(v['delta']['hm']['per_rng'][str(seed)]['positive'] for seed in (20261106,20261107))
    lines.append('| %s | %.4f | %.4f | **%+.4f** | %d/5 | %d/10 |' %
                 (row['label'],h['source']['hm'],h['readout']['hm'],h['delta']['hm'],h['positive_hm_registrations'],positive_rng))
lines += [
'',
'源概率和新读出来自同一冻结模型的同次前向。各 RNG 先在完整查询范围累计混淆矩阵得到指标，再做注册内两RNG等权、最后五注册等权；ΔHM为注册内配对差的均值。HM不能由已平均的Base/Novel反算，也不平均场景HM。ScanNet200每次312个扫描，ScanNet++每次50个原始场景；均回到原始点轴。',
'',
'## 3. Base、Novel、mIoU和准确率取舍',
'',
'| 设置 | Base 源→读出（Δ） | Novel 源→读出（Δ） | mIoU Δ | Accuracy Δ |',
'|---|---:|---:|---:|---:|',
]
for row in rows:
    h=row['hop3d'];s=h['source'];r=h['readout'];d=h['delta']
    lines.append('| %s | %.2f→%.2f（%+.3f） | %.2f→%.2f（%+.3f） | %+.3f | %+.3f |' %
                 (row['label'],s['base_iou'],r['base_iou'],d['base_iou'],s['novel_iou'],r['novel_iou'],d['novel_iou'],d['miou'],d['accuracy']))
lines += [
'',
'ScanNet200两设置的平均Base近乎不变，Novel及HM提升，但点准确率分别下降0.667和0.999个百分点；不能写成所有指标全面提升。ScanNet++两设置的平均Base、Novel、HM、mIoU和准确率均提高。Base的逐注册改善并不一致，具体取舍保留在完整明细。',
'',
'所有注册HM为正不代表收益等幅：例如ScanNet++ 1-shot注册5只有约+0.217，注册1约+4.664。这里只作配对描述，不把两个推理RNG称为独立训练种子，也不据此声称统计显著性。',
'',
'## 4. 可用于后续论文组织的双源模型主表',
'',
'| 源模型 | 设置 | 源 HM | 加同类读出 HM | 配对 ΔHM |',
'|---|---|---:|---:|---:|',
]
for model in ('hop3d','dualteacher'):
    for row in rows:
        if model=='hop3d':
            s=row[model]['source'];r=row[model]['readout'];d=row[model]['delta']
            name='HOP3D复现（本次）'
        else:
            s=row[model]['source'];r=row[model]['raw'];d=row[model]['delta']
            name='双教师学生（既有封存）'
        lines.append('| %s | %s | %.4f | %.4f | %+.4f |' % (name,row['label'],s['hm'],r['hm'],d['hm']))
lines += [
'',
'两块的增益都相对于各自同源基线。不能把跨源绝对HM差当作读出贡献，或据此声称HOP3D全面优于双教师。HOP3D使用完全相同的支持预算、λ/α候选、温度拟合规则和1/5-shot折法；每个HOP3D注册只从自己的支持集重估参数，不直接搬用双教师已选的B/T/α。双教师ScanNet200 5-shot一行取20261108封存的原始256维linear分支，其余三行取20261109四设置封存。',
'',
'论文建议表述：在两种冻结源模型上，相同的支持集引导读出均改善了四种广义少样本分割设置的HM，说明该收益能够跨训练来源迁移。保留“相近架构”边界；不写成跨任意架构的普适性。',
'',
'## 5. 历史论文数字与本次重算的区别',
'',
'| 设置 | 历史HOP3D参考HM | 本次重算源HM | 差值 |',
'|---|---:|---:|---:|',
]
historical={'sc200_k1':43.12,'sc200_k5':44.56,'scpp_k1':31.01,'scpp_k5':34.28}
for row in rows:
    current=row['hop3d']['source']['hm'];old=historical[row['setting']]
    lines.append('| %s | %.2f | %.4f | %+.4f |' % (row['label'],old,current,current-old))
lines += [
'',
'历史值只用于来源和数量级核对。本次使用固定两组推理RNG、冻结特征提取与独立封存配方；与历史单次日志存在小幅差异，不能将原表数字原样作为本次配对分母。所有增益均以本次重算source计算，既没有替换历史成绩，也没有按查询结果更换checkpoint或重新调参。',
'',
'## 6. 统一验收',
'',
'- 阶段覆盖：20套支持、20套选择、40套查询、20套独立评价全部完整，四设置各5/5注册。',
'- 所有20份源checkpoint、原配置、受控配置和支持TXT哈希对齐；177份实际Pointcept源码及方法bundle/tool/protocol/manifest身份未变。',
'- 全部支持库特征有限、全类覆盖、无重复scene/point；ScanNet++各注册点数与原几何验收基线全部一致。',
'- 每注册support/select/两query的冻结模型状态指纹一致；GPU阶段实际设备均为GPU7，选参为CPU4；AMP/TF32关闭。',
'- source与zero的查询复制及最终混淆/指标一致；20条注册均通过完整provenance校验，metrics由混淆矩阵复算一致。',
'- evaluator先验证两个完整query seal和所有预测成员，再读取查询真值；支持选参与查询前向不读query GT。',
'- 单个受控配置适配仅将sc200_k5_r1的可视化测试类别名规范为标准测试类，原字节同时保留；没有更换权重、测试变换或方法。早期失败版本/输出保留。',
'',
'## 7. 实际成本与保存',
'',
'| 项目 | 本次实际用时 |',
'|---|---:|',
'| 20套支持库整批 | %.3f小时 |' % cost['support_batch_wall_hours'],
'| 40次完整查询整批 | %.3f小时 |' % cost['query_batch_wall_hours'],
'| CPU选参子进程合计（含启动和身份检查） | %.1f秒 |' % cost['stage_subprocess_wall_seconds']['select'],
'| 独立评价子进程合计 | %.1f秒 |' % cost['stage_subprocess_wall_seconds']['evaluate'],
'| GPU7支持＋查询阶段占用时间合计 | %.3f GPU小时 |' % cost['gpu_stage_subprocess_wall_hours'],
'| 支持开始到评价结束的经过时间 | %.3f小时 |' % cost['elapsed_from_support_start_to_evaluation_end_hours'],
'',
'上述GPU小时是单GPU阶段的墙钟占用时间，不是GPU kernel纯计算时间。完整阶段包含支持/选参/两RNG查询/评价；不含先前的环境恢复、smoke及失败预检。原自动汇总中的“阶段总秒/注册”只包含有cost.json的部分阶段，不能当作完整成本；完整口径以单独成本报告为准。',
'',
'最终758个小产物已备份到本机并逐成员核SHA，约18.06MB原始内容、4.50MB归档。包括全部指标、混淆矩阵、选参、来源、seal、runtime、cost及批次终态；本机这份归档不含大逐点预测、bank本体或checkpoint，后者仍在服务器持久根。',
'',
'远端完整实验根：`/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3`。',
'',
'方法manifest SHA：`4744c991ca5cd2e9827e99e823c17d14558ec068d94cf912110586060844686f`。',
'',
'## 8. 证据入口',
'',
'- [完整四设置结果与逐注册明细](final_results_a1/reports/final_summary_a1/summary.md)。',
'- [机器可读配对结果](final_results_a1/reports/final_summary_a1/summary.json)。',
'- [全部注册统一验收](final_acceptance_a1/reports/final_unified_acceptance_a1.json)。',
'- [全部支持库统一验收](final_results_a1/reports/support_banks_all20_verified_a1.json)。',
'- [完整阶段成本](final_results_a1/reports/final_complete_cost_a1.json)。',
'- [双源模型对照JSON](双源模型配对结果_20261125.json)。',
'- [小产物本机备份验收](final_artifact_archive_a1/receipt.json)；[逐成员索引](final_artifact_archive_a1/extracted/artifact_index.json)。',
'- [固定协议](HOP3D读出迁移_固定协议_v1.md)；[单字段配置适配补充](HOP3D读出迁移_配置适配补充_v2.md)；[全过程记录](HOP3D补实验_执行记录_20261123.md)。',
'',
'本次仅补实验、记录与结果归档；未修改第一篇论文、Overleaf、投稿系统或GitHub，未提交或推送Git。',
]
text='\n'.join(lines)+'\n'
assert len(text.encode('utf-8'))<240000
out=EXP/'HOP3D补实验_最终结果与论文口径_20261125.md'
with out.open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
print(str(out))
print('UTF8 bytes',len(text.encode('utf-8')))
