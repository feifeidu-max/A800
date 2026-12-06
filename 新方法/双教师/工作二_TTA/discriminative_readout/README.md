# N1：支持集闭式判别读出探针

状态：已完成，冻结为后续强基线；不是已成功的第二工作方法。完整结果见[执行报告](../实验记录/20261106_readout_n1/N1执行报告.md)。

- 输入：合法支持库7135个独立原点、固定7个开发扫描的同前向256D特征与57类概率。
- 方法：3 ridge＋3收缩LDA＋1余弦类均值；完整191物理房间OOF，support-only温度选择，4个固定融合比例，另7纯读出诊断。
- 不读取checkpoint、不导入torch、不使用GPU，不修改源模型；拟合只读合法支持标签，预测全封存后才读开发baseGT。
- 原实验CPU墙钟114.51秒。选中LDA开发IoU+0.2552点/净1199，但落后旧强简单对照且4/7场景净损，未解锁locked或正式val。

## 文件

- `run_probe.py`：冻结核心，需同目录`test_probe.py`用于源码哈希。
- `test_probe.py`：8项合成测试，已在本地与服务器各独立通过。
- `dispatch_probe.py`：固定输入根SHA和实际路径，单次手动提交、记录源码、1800秒内部及1830秒外部预算。已有job拒绝覆盖。
- `supervise_probe.py`：只读阻塞监督，中文阶段进度，完成/异常退出，不自动启动下一实验。
- `audit_n1.py`：独立读取保存预测与支持OOF，不导入核心、不重新预测；5596项检查和全部封存SHA通过。
- `pack_evidence.py`、`verify_archive.py`：紧凑归档与不解包验证。49个大型原分数文件留远端由seal绑定。
- `summarize_n1.py`：仅提取完整结果中的简明字段，不改变选择。

接口：

```text
python -I -B test_probe.py
python -I -B run_probe.py --bank-dir BANK --dev-dir DEV --out-dir NEW_EMPTY_OUT --wall-seconds 1800
```

直接CLI只核验内部身份，实际正式启动必须经过`dispatch_probe.py`的已批准根SHA检查。不要把本README命令当恢复旧实验或新增网格的授权。

远端已完成根：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_readout_20261106`。原输出`runs/N1`保持不变，审计在`audits/`。本地[归档](../实验记录/20261106_readout_n1/archive_download/compact_evidence.tar.gz)有37文件、348208761字节，已逐成员验证，无解包或执行。

支持已参与源模型训练，base开发来自训练场景，且经过多机制反复开发。OOF只隔离读出拟合，不能称编码器未见。当前的校准范围与raw-cosine预处理差异均在报告披露，不通过追加网格掩盖。
