# strict113 learned meta-router v2.1 风险约束 rescue router 报告

## 1. 任务定位
本阶段不扩数据、不补跑 5ep/20ep、不启动 segmentation 训练，而是把 learned router 改造成 fixed gate 后面的安全 rescue router。fixed gate PASS 保留原安全路径；仅在 fixed gate REJECT/RESERVE/NO_DIAGNOSTIC 区域尝试 rescue。

## 2. 数据与防泄漏审计
- 输入：`outputs/meta_router/strict_active_200/main_train_active_v2_qc_pass.csv`。
- QC-pass strict same-run 样本：113。
- reconstructed/backfill/full20-only 样本未进入训练。
- 禁止特征使用数：0；dataset/split/regis/pool/candidate identity、source_type、20ep metrics、reference metrics、delta_HM/base_drop/utility、budget label、query/test labels 均未作为 route-time feature。
- qcore 只作 hard mask；strict113 中 qcore 全为 1。

## 3. 验证协议与模型
- 使用 nested group-held-out：leave-one-registration/dataset/family/shot/pool-out，共 31 个 outer folds。
- 训练 logistic/elastic-net、ridge/elastic-net utility regression、multinomial、shallow tree、small GBDT，并比较 none/Platt/isotonic calibration 与 uncertainty abstention。
- 所有预处理、概率校准、tau_low、tau_high、risk_limit、p_risk_max 和 uncertainty threshold 只在 inner validation 中选择。

## 4. 主结果
- fixed gate：utility=-0.0014，base-risk=0.0029，top-k=0.6638，AUPRC=0.5011，ECE=0.3515，cost reduction=0.8545。
- v2.1 主模型 `budget_multinomial F4 platt` / `risk_constrained_rescue`：utility=-0.0027，base-risk=0.0028，top-k=0.6278，AUPRC=0.5949，ECE=0.3209，cost reduction=0.8485。
- base-risk 约束是否满足：True。主模型 base-risk 0.0028 <= fixed gate 0.0029。
- fixed+rescue 补充 `small_gbdt_regressor F1 none`：utility=-0.0012，base-risk=0.0034，top-k=0.6285。
- 可解释树 `shallow_tree F4 platt`：utility=-0.0018，base-risk=0.0034。

## 5. same-budget 与 v2/v2.1 对比
- `same_budget_comparison.csv` 按 selected_count 接近 fixed gate 筛选同预算候选。
- `v2_v21_comparison.csv` 汇总 v2 strict113 learned router 与 v2.1 risk rescue router。
- 当前 v2.1 主模型达成风险约束，但 utility 仍低于/接近 fixed gate；应作为风险约束 rescue 的诚实证据，而不是宣称全面优于 fixed gate。

## 6. fixed gate missed-positive rescue
- unique recovered candidate：42。
- unique recovered pool：10。
- 典型 recovered candidates：
  - `k1_scannetpp_regis1_c05`：fixed=REJECT，delta_HM=0.0487，utility=0.0464，base_drop=0.0000，recovered=322。
  - `k1_scannetpp_regis1_c05__strictrep01`：fixed=REJECT，delta_HM=0.0402，utility=0.0379，base_drop=0.0000，recovered=378。
  - `k1_scannetpp_regis1_c06`：fixed=REJECT，delta_HM=0.0308，utility=0.0285，base_drop=0.0000，recovered=258。
  - `k1_scannetpp_regis1_c01`：fixed=RESERVE，delta_HM=0.0277，utility=0.0254，base_drop=0.0000，recovered=196。
  - `k1_scannetpp_regis2_c06`：fixed=REJECT，delta_HM=0.0278，utility=0.0250，base_drop=0.0022，recovered=338。
  - `k1_scannetpp_regis1_c06__strictrep01`：fixed=REJECT，delta_HM=0.0270，utility=0.0247，base_drop=0.0000，recovered=396。
  - `k5_scannetpp_regis5_c05`：fixed=NO_DIAGNOSTIC，delta_HM=0.0266，utility=0.0243，base_drop=0.0000，recovered=64。
  - `k1_scannetpp_regis1_c02__strictrep01`：fixed=REJECT，delta_HM=0.0253，utility=0.0230，base_drop=0.0000，recovered=348。

## 7. worst-group 风险
主模型最弱 held-out group：
- leave-one-pool-out/k1_scannetpp_regis2: n=7，utility=-0.0185，base-risk=0.0234，top-k=0.0000，AUPRC=0.8056。
- leave-one-family-out/classwise_calibration: n=32，utility=-0.0164，base-risk=0.0133，top-k=0.9286，AUPRC=0.1490。
- leave-one-dataset-out/scannetpp: n=68，utility=-0.0148，base-risk=0.0061，top-k=0.7000，AUPRC=0.5694。
- leave-one-pool-out/k1_scannet200_regis2: n=5，utility=-0.0125，base-risk=0.0000，top-k=1.0000，AUPRC=nan。
- leave-one-registration-out/regis3: n=23，utility=-0.0103，base-risk=0.0159，top-k=0.5000，AUPRC=0.2330。

## 8. 执行边界
本阶段为 CPU-only sklearn 小模型训练；没有 GPU 训练负载，因此没有伪造 GPU6/7 负载，也没有调用 wait_remote_experiment.py。训练期间使用 joblib 多核 CPU worker；结束后无残留训练进程。

## 9. 结论
v2.1 的价值不是替代 fixed gate，而是在 fixed gate 后提供显式风险约束的 rescue 分支。当前结果证明可以在 base-risk 不高于 fixed gate 的约束下，从历史 5ep candidate-flow 学到一个保守 rescue boundary，并恢复 fixed gate 错过的正收益候选；但 utility 没有形成决定性提升，因此论文中应保守表述为补充证据。
