# 固定数值版本86模型工具交付说明

日期：2026-11-07。两个 Python 工具已冻结，本说明仅保存实际命令、来源和使用边界。

## 文件与版本

工作区根目录：`C:/Ai/a800/新方法/双教师/work2_cross_domain`

| 文件（相对工作区根目录） | SHA256 |
|---|---|
| `round2/build_fixed86_registry.py` | `9ca8d69db4bad0632fbdf5a337a25a89fae248aaeb0dbfacec5607f8fac8c53e` |
| `round2/audit_fixed86_score.py` | `7beab0f24932e2dae008ba78e5c24fdc11ca0cf2439a51815d160d208c070ddb` |
| `evidence/lf1_supplement_v1/audits/fixed86_weights_only_audit01.json` | `066c30933899a2dc7f8efe972adcd9282f4cd4d8b65fc175d307d38fe6bd9a08` |

新服务器快照中，两个工具同目录需要原冻结依赖：

- `audit_final_score.py`：`8a00127188f747e88bafa854f294f203ed5c5e9aeedb17835af05e02c9904817`
- `audit_training_delivery.py`：`80630b5afa754a3258d76ae70d15bf6bcbab9b2d960c0971b8a6e320262c5e3c`
- `build_thesis_analysis.py`（评分审计使用）：`bb44533a67c0e7037a41608b9068554c6e550ffa4622269fd5a729fa5da57726`

## 已执行的真实权重核验

下列为 Windows Git Bash 中实际执行并成功落盘的完整命令，不是待执行模板。输出文件已存在，工具拒绝覆盖。`site.getusersitepackages()` 仅用于补入本机已有的 CPU Python 依赖；没有安装包或调用 GPU。

```bash
python -I -B -c "import sys,site,runpy; sys.path.append(site.getusersitepackages()); root='C:/Ai/a800/新方法/双教师/work2_cross_domain'; remote='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu/round2/'; sys.argv=[root+'/round2/build_fixed86_registry.py','--validate-weights-only','--weights-audit-out',root+'/evidence/lf1_supplement_v1/audits/fixed86_weights_only_audit01.json','--original-registry',root+'/evidence/round2_confirmation_v1/registry/models.json','--supplement-registry',root+'/evidence/lf1_supplement_v1/train/models.json','--merge-checks',root+'/evidence/lf1_supplement_v1/supplement_lf1_registry72_01/merge_checks.json','--training-audit',root+'/evidence/round2_confirmation_v1/audits/training_delivery_audit_v1.json','--path-map',remote+'confirmation01='+root+'/evidence/round2_confirmation_v1/train_main','--path-map',remote+'ablation01='+root+'/evidence/round2_confirmation_v1/train_ablation','--path-map',remote+'supplement_lf1_train01='+root+'/evidence/lf1_supplement_v1/train']; runpy.run_path(sys.argv[0],run_name='__main__')"
```

实际退出码为0，CPU Torch版本为`2.14.0+cpu`。核验104个检查点（原68＋补训36）：18个重复B2的真实张量、采样指纹、曝光和中间采样记录一致；全部104头的源四张量一致。最终86组合为原68行原样保留＋18个新增LF1，20个LF1统一按后验机制补证披露。

- `production_registry_written=false`，`numerical_runtime_verified=false`：本权重证据不是正式86注册表，也不代替数值运行时验收。
- 权重证明 `verification_sha256`：`861729bddfb7694b33cc07a7ba7c62e14e04524ca51a275cfb54a5e305f6a887`
- 权重审计去自字段 canonical `audit_sha256`：`5fe4587a63b0f3f41a59b2b75fe4f8bf3087e4e4cfa718a236e7ed9783ccc477`
- 完整证据保存104行检查点、逐张量、result和采样摘要哈希，并绑定以下四个输入的原文件SHA、完整canonical SHA及字节数。

## 来源路径与映射

实际读取的四个输入均为本地实件：

1. `C:/Ai/a800/新方法/双教师/work2_cross_domain/evidence/round2_confirmation_v1/registry/models.json`
2. `C:/Ai/a800/新方法/双教师/work2_cross_domain/evidence/lf1_supplement_v1/train/models.json`
3. `C:/Ai/a800/新方法/双教师/work2_cross_domain/evidence/lf1_supplement_v1/supplement_lf1_registry72_01/merge_checks.json`
4. `C:/Ai/a800/新方法/双教师/work2_cross_domain/evidence/round2_confirmation_v1/audits/training_delivery_audit_v1.json`

服务器根目录为 `/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_cross_domain_20261106_gpu`。上述命令将其 `round2/confirmation01`、`round2/ablation01`、`round2/supplement_lf1_train01` 分别映射到本地 `train_main`、`train_ablation`、`lf1_supplement_v1/train`，读取各目录中的真实 `head_*.pth`、`result_*.json`、`training_summary.json` 和 `models.json`。路径映射只改变读取位置，不修改注册表中的执行路径或原68行。

另已用下列真实数值验收实件完成 `make_numerical_binding` 和 `validate_reference` 本地联调，通过后未再次运行GPU：

- 验收报告：`C:/Ai/a800/新方法/双教师/work2_cross_domain/evidence/round2_confirmation_v1/audits/fixed_numerical_validation01.json`
- 两进程报告：同一 `round2_confirmation_v1` 目录下的 `fixed_multi01/multiscene_probe.json`、`fixed_multi02/multiscene_probe.json`
- 本地运行时：`C:/Ai/a800/新方法/双教师/work2_cross_domain/round2/fixed_spconv_runtime.py`，对应服务器 `round2/fixedruntimecode02/fixed_spconv_runtime.py`
- 策略：`C:/Ai/a800/新方法/双教师/work2_cross_domain/round2/fixedpolicy01/policy.json`
- 验收 `report_sha256`：`b0af77ff5a5efc1bcfda814e645060f69f510552f45d98eede01a77c110feebb`
- `runtime_identity_sha256`：`24253c20623eae8d8d7e2e9cb2d146cc21607b9de8d069c2cd7f34a00f8b24cb`

## 生产接口与审计边界

构建器生产调用必需参数：`--original-registry --supplement-registry --merge-checks --training-audit --policy --runtime-module --numerical-validation --out`。所有输入使用真实绝对路径；`--out` 必须是新文件。服务器原路径直接可读时不需要映射；跨主机使用可重复的 `--path-map REMOTE=LOCAL`。若本地校验、服务器执行，policy/runtime/validation还可分别指定 `--policy-execution-path`、`--runtime-execution-path`、`--validation-execution-path`，并提供对应读取映射。

评分审计调用必需参数：`--score --registry --prediction-manifest --out`，输出目录必须新建。它读取完整86评分JSON、注册表及来源JSON、预测manifest、manifest相邻 `scenes/` 中全部50个 `.complete.json`、实际数值验收及两进程证据JSON。

**审计读取预测元数据，不重新读取4300个预测NPZ，不读取query GT、原始几何或检查点张量。** 全部4300预测文件的字节哈希、原点覆盖及“全部预检通过后才读GT”仍由上游 `predcode04` 评分器负责；本工具核对其声明与身份链，再独立从每模型25×26整数CM复算指标和统计。数值库实件检查由执行主机上的验收器和预测器负责，本地审计核对已绑定的静态身份及证据文件。

输出合同：

- `audit.json`：`schema=fixed86_score_audit_v1`，成功时保存 `numerical_runtime`；仅在实际门禁通过后写入 `checks.numerical_runtime_actual_pass_verified=true` 和 `checks.prediction_manifest_verified=true`。
- `tables.json`：`schema=fixed86_score_tables_v1`；`audit.outputs["tables.json"]` 包含 `file`、`file_sha256`、`tables_sha256`。
- `固定86统一重评统计.md`：中文结果表。主三方案与LF1后验结果分别列示；保留六组比较×两shot、分seed和先seed后trial统计、全部负trial、逐类IoU/召回/精确率及GT流动。
- 失败仅发布 `passed=false` 的审计文件，不发布统计表。旧68注册表、评分和审计不覆盖、不混入本次数值版本。

已执行 `build_fixed86_registry.py --self-test`（12项）和 `audit_fixed86_score.py --self-test`（24项），全部通过；两文件通过Python 3.8 AST检查。交付时尚未生成正式86评分，因此没有生产86评分审计PASS声明。
