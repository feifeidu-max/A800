# FedFold-3D 实验封盘总审计清单（FINAL_AUDIT_MANIFEST）

- **生成时间**：2026-12-02（北京时间），由 `build_final_audit_manifest_20261202.py` 只读生成。
- **核验根目录**：`/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP`
- **封盘口径**：所有指标均来自「预测封条 + 独立评分」成对产物；预测封条一律 `query_labels_read=false`。
- **库存文件**：`audit_inventory_20261202.json`（SHA-256 `78bc48804e2172d0dea9a5edb913b5822d02e013950e32ccf28298f35f97c206`）。

## 1. 结果矩阵与封条配对

| Block | 折 | scope | 评分 eval.json SHA-256 | 预测封条 SHA-256 | 状态 |
|---|---:|---|---|---|---|
| E2.sc200.dual | 1 | `dualteacher_sc200_k5_r1` | `f1f85774f1e7` | `4c5db73b61e8` | completed |
| E2.sc200.dual | 2 | `dualteacher_sc200_k5_r2` | `bd5a06914290` | `1c609150c620` | completed |
| E2.sc200.dual | 3 | `dualteacher_sc200_k5_r3` | `2c71db8b48a7` | `92030e7bb727` | completed |
| E2.sc200.dual | 4 | `dualteacher_sc200_k5_r4` | `ecff22b31a32` | `15f8d1dd4408` | completed |
| E2.sc200.dual | 5 | `dualteacher_sc200_k5_r5` | `9e967b694beb` | `9bc51226324e` | completed |
| E2.scpp.dual | 1 | `dualteacher_scpp_k5_r1` | `feb69b2f5cec` | `53f2b02ea74c` | completed |
| E2.scpp.dual | 2 | `dualteacher_scpp_k5_r2` | `10b59b1dd063` | `416ff95c9e71` | completed |
| E2.scpp.dual | 3 | `dualteacher_scpp_k5_r3` | `4c2ea7fca4b0` | `5d0b26a40a96` | completed |
| E2.scpp.dual | 4 | `dualteacher_scpp_k5_r4` | `14acd07c3e20` | `c649e9cfb10c` | completed |
| E2.scpp.dual | 5 | `dualteacher_scpp_k5_r5` | `e4e4f3ba2b19` | `e0aaa9951aa3` | completed |
| E2.sc200.hop3d | 1 | `hop3d_sc200_k5_r1` | `0849ccbafb53` | `5178889aa882` | completed |
| E2.sc200.hop3d | 2 | `hop3d_sc200_k5_r2` | `a21bdb484ad2` | `8b1f2021f79a` | completed |
| E2.sc200.hop3d | 3 | `hop3d_sc200_k5_r3` | `a9b17475e114` | `13ab0aab79b5` | completed |
| E2.sc200.hop3d | 4 | `hop3d_sc200_k5_r4` | `de9a8052fddb` | `9263a86a9f5b` | completed |
| E2.sc200.hop3d | 5 | `hop3d_sc200_k5_r5` | `bc77fbac2cf3` | `d4b919406b06` | completed |
| E2.scpp.hop3d | 1 | `hop3d_scpp_k5_r1` | `998ae9c493db` | `f8645bdc3e92` | completed |
| E2.scpp.hop3d | 2 | `hop3d_scpp_k5_r2` | `b17590f39863` | `a3c1af3d1033` | completed |
| E2.scpp.hop3d | 3 | `hop3d_scpp_k5_r3` | `b2ad223aee65` | `a13ea93b97ea` | completed |
| E2.scpp.hop3d | 4 | `hop3d_scpp_k5_r4` | `bf2101a0cf8f` | `74424ae03729` | completed |
| E2.scpp.hop3d | 5 | `hop3d_scpp_k5_r5` | `185637fc44e6` | `cbb80be3d578` | completed |
| E5.sc200.fused | 1 | `dualteacher_sc200_k5_r1` | `ad872f279a61` | `bd8abf3a9dbe` | completed |
| E5.sc200.fused | 2 | `dualteacher_sc200_k5_r2` | `95fb0916b9a9` | `e23d16097b37` | completed |
| E5.sc200.fused | 3 | `dualteacher_sc200_k5_r3` | `bd2c406ead23` | `d4ad37271b99` | completed |
| E5.sc200.fused | 4 | `dualteacher_sc200_k5_r4` | `729dd8c27caf` | `1a0375bcf682` | completed |
| E5.sc200.fused | 5 | `dualteacher_sc200_k5_r5` | `3eccd280dab6` | `52b1dfd9ed6e` | completed |
| E4.scpp.dp7 | 1 | `dualteacher_scpp_k5_r1` | `8f16fa58d18c` | `b769cca10b3d` | completed |
| E4.scpp.dp7 | 2 | `dualteacher_scpp_k5_r2` | `ab0ae0c0a749` | `9ce9032c3c84` | completed |
| E4.scpp.dp7 | 3 | `dualteacher_scpp_k5_r3` | `73c68e550282` | `24b8989591f7` | completed |
| E4.scpp.dp7 | 4 | `dualteacher_scpp_k5_r4` | `ec000b0fcbb5` | `ac420a0f0d93` | completed |
| E4.scpp.dp7 | 5 | `dualteacher_scpp_k5_r5` | `47ff1a364abc` | `5288820cc150` | completed |

### 1.1 E6 单头查询评分源（三基座归因与 Phase1 五注册）

| 来源 | 覆盖 | eval.json SHA-256 |
|---|---|---|
| `e6sc200n01_evaluation` | `phase1_reextract_sc200_k5_r1`, `phase1_reextract_sc200_k5_r2`, `phase1_reextract_sc200_k5_r3`, `phase1_reextract_sc200_k5_r4`, `phase1_reextract_sc200_k5_r5`, `dualteacher_sc200_k5_r1`, `hop3d_sc200_k5_r1` | `72b3fab3d9fb` |
| `phase1_scpp_sealed_cpu/result` | `phase1_scpp_k5_r1`, `phase1_scpp_k5_r2`, `phase1_scpp_k5_r3`, `phase1_scpp_k5_r4`, `phase1_scpp_k5_r5` | `ef58588710bc` |

## 2. 预测封条清单（35 件）

| scope | 分支 | 状态 | 读查询标签 | checkpoint SHA-256 | 路径 |
|---|---:|---|---|---|---|
| `dualteacher_sc200_k5_r2` | 100 | sealed | False | `abfc4f6a84ee` | `aligned101_dualteacher_sc200_k5_r2/result` |
| `dualteacher_sc200_k5_r3` | 100 | sealed | False | `cd27f08a182a` | `aligned101_dualteacher_sc200_k5_r3/result` |
| `dualteacher_sc200_k5_r4` | 100 | sealed | False | `79981f3723bc` | `aligned101_dualteacher_sc200_k5_r4/result` |
| `dualteacher_sc200_k5_r5` | 100 | sealed | False | `dd9af390c49f` | `aligned101_dualteacher_sc200_k5_r5/result` |
| `dualteacher_scpp_k5_r1` | 97 | sealed | False | `eb87de929c97` | `aligned_dualteacher_scpp_k5_r1/result` |
| `dualteacher_scpp_k5_r2` | 97 | sealed | False | `e8826f394bbb` | `aligned_dualteacher_scpp_k5_r2/result` |
| `dualteacher_scpp_k5_r3` | 97 | sealed | False | `c060683be14b` | `aligned_dualteacher_scpp_k5_r3/result` |
| `dualteacher_scpp_k5_r4` | 97 | sealed | False | `cd085176ee87` | `aligned_dualteacher_scpp_k5_r4/result` |
| `dualteacher_scpp_k5_r5` | 97 | sealed | False | `9d58d2c21ea8` | `aligned_dualteacher_scpp_k5_r5/result` |
| `dualteacher_sc200_k5_r1` | 2 | sealed | False | `9e1818014dfa` | `e6sc200n01_r1_dual/result` |
| `hop3d_sc200_k5_r1` | 2 | sealed | False | `e2dd5678e06e` | `e6sc200n01_r1_hop3d/result` |
| `hop3d_sc200_k5_r1` | 100 | sealed | False | `e2dd5678e06e` | `formal100_hop3d_sc200_k5_r1_res57/result` |
| `hop3d_sc200_k5_r2` | 100 | sealed | False | `fbe626a95d68` | `formal100_hop3d_sc200_k5_r2_res57/result` |
| `hop3d_sc200_k5_r3` | 100 | sealed | False | `942efc2a115e` | `formal100_hop3d_sc200_k5_r3_res75/result` |
| `hop3d_sc200_k5_r4` | 100 | sealed | False | `f34208ceb229` | `formal100_hop3d_sc200_k5_r4_res75/result` |
| `hop3d_sc200_k5_r5` | 100 | sealed | False | `568caa202494` | `formal100_hop3d_sc200_k5_r5_res74/result` |
| `hop3d_scpp_k5_r3` | 100 | sealed | False | `7f80c2fa0f81` | `formal100_hop3d_scpp_k5_r3_res75/result` |
| `hop3d_scpp_k5_r4` | 100 | sealed | False | `2a9325a03da9` | `formal100_hop3d_scpp_k5_r4_res74/result` |
| `hop3d_scpp_k5_r5` | 100 | sealed | False | `0bedb83f8251` | `formal100_hop3d_scpp_k5_r5_res75/result` |
| `dualteacher_sc200_k5_r1` | 88 | sealed | False | `9e1818014dfa` | `full_dualteacher_sc200_k5_r1/result` |
| `dualteacher_sc200_k5_r2` | 87 | sealed | False | `abfc4f6a84ee` | `full_dualteacher_sc200_k5_r2/result` |
| `dualteacher_sc200_k5_r3` | 87 | sealed | False | `cd27f08a182a` | `full_dualteacher_sc200_k5_r3_retry/result` |
| `dualteacher_sc200_k5_r4` | 87 | sealed | False | `79981f3723bc` | `full_dualteacher_sc200_k5_r4/result` |
| `dualteacher_sc200_k5_r5` | 87 | sealed | False | `dd9af390c49f` | `full_dualteacher_sc200_k5_r5_retry/result` |
| `hop3d_sc200_k5_r1` | 87 | sealed | False | `e2dd5678e06e` | `full_hop3d_sc200_k5_r1/result` |
| `dualteacher_scpp_k5_r1` | 7 | sealed | False | `eb87de929c97` | `p0_dp7_dualteacher_scpp_k5_r1_res57/result` |
| `dualteacher_scpp_k5_r2` | 7 | sealed | False | `e8826f394bbb` | `p0_dp7_dualteacher_scpp_k5_r2_res57/result` |
| `dualteacher_scpp_k5_r3` | 7 | sealed | False | `c060683be14b` | `p0_dp7_dualteacher_scpp_k5_r3_res57/result` |
| `dualteacher_scpp_k5_r4` | 7 | sealed | False | `cd085176ee87` | `p0_dp7_dualteacher_scpp_k5_r4_res57/result` |
| `dualteacher_scpp_k5_r5` | 7 | sealed | False | `9d58d2c21ea8` | `p0_dp7_dualteacher_scpp_k5_r5_res57/result` |
| `hop3d_scpp_k5_r1` | 100 | sealed | False | `7fbca30c3c79` | `p1_hop3d_scpp_k5_r1_res73/result` |
| `hop3d_scpp_k5_r2` | 100 | sealed | False | `48bae4d3446f` | `p1_hop3d_scpp_k5_r2_res73/result` |
| `dualteacher_sc200_k5_r1` | 101 | sealed | False | `9e1818014dfa` | `r1_accel_gpu5/result` |
| `dualteacher_sc200_nested10_r1` | 5 | sealed | False | `9e1818014dfa` | `sc200_nested10_r1_query_gpu7/result` |
| `None` | None | sealed | False | `9e1818014dfa` | `sc200_validation_gpu5/result` |

## 3. 独立评分封条清单（38 件）

| 目录 | 状态 | GT 打开数 | SHA-256 |
|---|---|---:|---|
| `d12_blueprint_aligned_eval` | sealed | None | `fedac0944e17` |
| `d12_evaluation_try01` | sealed | None | `48c971e91255` |
| `e6sc200n01_evaluation` | sealed | 312 | `a713c26677cd` |
| `formal_hop3d_runs_res57_20261201/hop3d_sc200_k5_r1/evaluation` | sealed | 312 | `2111e9b0a8bd` |
| `formal_hop3d_runs_res57_20261201/hop3d_sc200_k5_r2/evaluation` | sealed | 312 | `e1d27b932290` |
| `formal_hop3d_runs_res74_20261201/hop3d_sc200_k5_r5/evaluation` | sealed | 312 | `ea699f3d96d2` |
| `formal_hop3d_runs_res74_20261201/hop3d_scpp_k5_r4/evaluation` | sealed | 50 | `58e751b80165` |
| `formal_hop3d_runs_res75_20261201/hop3d_sc200_k5_r3/evaluation` | sealed | 312 | `40dc268f4f19` |
| `formal_hop3d_runs_res75_20261201/hop3d_sc200_k5_r4/evaluation` | sealed | 312 | `a8094b54fe02` |
| `formal_hop3d_runs_res75_20261201/hop3d_scpp_k5_r3/evaluation` | sealed | 50 | `532a46b6ca5e` |
| `formal_hop3d_runs_res75_20261201/hop3d_scpp_k5_r5/evaluation` | sealed | 50 | `29efb7abbc1e` |
| `full_query_batch_res35/dualteacher_sc200_k5_r1_evaluation` | sealed | 312 | `31823d4f3830` |
| `full_query_batch_res35/dualteacher_sc200_k5_r2_evaluation` | sealed | 312 | `1fa7a59e6fd8` |
| `full_query_batch_res35/dualteacher_sc200_k5_r4_evaluation` | sealed | 312 | `b1b35a218622` |
| `full_query_batch_res57/hop3d_sc200_k5_r1_evaluation` | sealed | 312 | `97655e29b79a` |
| `gpu5_retry_tail/dualteacher_sc200_k5_r3_evaluation` | sealed | 312 | `f114b7ef025a` |
| `gpu5_retry_tail/dualteacher_sc200_k5_r5_evaluation` | sealed | 312 | `963f2f0cddd5` |
| `gpu5_retry_tail/r1_101_evaluation` | sealed | 312 | `c0c87bcaa4d5` |
| `gpu6_accel_supplement/dualteacher_sc200_k5_r2_evaluation` | sealed | 312 | `63eecef3d0dd` |
| `gpu6_accel_supplement/dualteacher_sc200_k5_r3_evaluation` | sealed | 312 | `48295d370027` |
| `gpu6_accel_supplement/dualteacher_sc200_k5_r4_evaluation` | sealed | 312 | `86a1b2b2a88d` |
| `gpu6_accel_supplement/dualteacher_sc200_k5_r5_evaluation` | sealed | 312 | `da8532bd97ad` |
| `nested10_sc200_r1_independent_eval_gpu7` | sealed | 312 | `0c29f4853333` |
| `p1_hop3d_res73_20261201_run01/hop3d_scpp_k5_r1/evaluation` | sealed | 50 | `06f3999019cb` |
| `p1_hop3d_res73_20261201_run01/hop3d_scpp_k5_r2/evaluation` | sealed | 50 | `d726c4db7f0d` |
| `result` | sealed | 50 | `2da8b35a0f26` |
| `sc200_independent_eval_gpu5` | sealed | 312 | `d041da81e0d3` |
| `scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r1/evaluation` | sealed | 50 | `80d01239960e` |
| `scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r2/evaluation` | sealed | 50 | `cee3c8619c09` |
| `scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r3/evaluation` | sealed | 50 | `b21dd639fa61` |
| `scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r4/evaluation` | sealed | 50 | `33f1435e9967` |
| `scpp_dp7_runs_res57_20261201_run01/dualteacher_scpp_k5_r5/evaluation` | sealed | 50 | `3d320fd4764a` |
| `scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r1_scores` | sealed | 50 | `70032787bedb` |
| `scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r2_scores` | sealed | 50 | `6750800413ab` |
| `scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r3_scores` | sealed | 50 | `377ca0ceb58b` |
| `scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r4_scores` | sealed | 50 | `5d7f4fcca791` |
| `scpp_dual_query_aligned_gpu6_flat/dualteacher_scpp_k5_r5_scores` | sealed | 50 | `e875b45349d9` |
| `scpp_stream_full_independent_eval_gpu7` | sealed | 50 | `b75e5bac3542` |

## 4. 失败件与归档索引（12 件，全部保留、从未覆盖）

| 目录 | 退出码 | 墙钟 | 保留期号 | 原因与处置 |
|---|---:|---:|---|---|
| `aligned101_dualteacher_sc200_k5_r2_axisbug_attempt1` | 1 | 1.5 s | #57/GPU6 | 查询入口读取 V2 args 中不存在的 expected_branches，AttributeError；归档后改用模块级 AXIS 字典，重跑成功 |
| `aligned101_dualteacher_sc200_k5_r3_axisbug_attempt1` | 1 | 0.3 s | #57/GPU6 | 同上，参数轴缺陷，归档 |
| `aligned101_dualteacher_sc200_k5_r4_axisbug_attempt1` | 1 | 0.3 s | #57/GPU6 | 同上，参数轴缺陷，归档 |
| `aligned101_dualteacher_sc200_k5_r5_axisbug_attempt1` | 1 | 0.3 s | #57/GPU6 | 同上，参数轴缺陷，归档 |
| `gpu6_accel_supplement_axisbug_attempt1` | — | — | #57/GPU6 | 同一参数轴缺陷的批量尝试，4 折 predict_rc=1，completed 记为 needs_review；归档保留 |
| `full_dualteacher_sc200_k5_r3` | 124 | 7,090.2 s | #35/GPU5 | 单任务 7,200 s 上限触发 SIGTERM，停在 310/312 场；后以 8,400 s 有界重跑于 gpu5_retry_tail 成功 |
| `full_dualteacher_sc200_k5_r5` | 124 | 7,090.3 s | #35/GPU5 | 同上；8,400 s 重跑后 predict_rc=0 / evaluation_rc=0 |
| `e6_sc200_r1_dual_res35` | 3 | 0 s | #35/GPU5 | 启动闸门拒绝：占用阈值未满足（occupancy threshold not met），未运行 |
| `sc200_validation_try01` | 3 | 0 s | — | 启动闸门拒绝：GPU 忙（used 8,655 MiB / free 72,567 MiB），未运行 |
| `scpp_active_gate_res36` | 3 | 0 s | #36/GPU7 | 启动闸门拒绝：占用阈值未满足；即 ScanNet++ 旧跨历史硬门，未产出预测 |
| `scpp_gate_gpu5` | 1 | 22.4 s | #35/GPU5 | 跨历史回放一致性闸门 parity=False（旧包与新进程不逐位一致）；按设计拒绝放行，归档为诚实边界证据 |
| `e7_bundle_replay_gpu7` | 2 | 33.2 s | #36/GPU7 | E7 冷包跨历史回放 0/3 逐位匹配（status=mismatch）；归档，不作为跨历史一致性证据 |

## 5. 冻结结果总表

- `FROZEN_RESULTS_20261202.csv`：2457 行长表（block/dataset/model_family/fold/branch/hm/base_iou/novel_iou + 两级 SHA）。
- `FROZEN_RESULTS_20261202.json`：493 条五折聚合（均值/样本标准差/极值）+ 逐折 provenance + 缺失源清单。
- CSV SHA-256：`f2bcb603284e2a4492c0642c6f4898b4ab41fb0b1e85f49e4652d2e916956444`
- JSON SHA-256：`21391a40f46440c081d8e6bd29ffe15492aa3a2a32067aae3256728702cfde67`
- 缺失源：无

### 5.1 论文关键聚合（五折均值 ± 样本标准差）

| Block | 分支 | n | HM |
|---|---|---:|---|
| E2.sc200.dual | `e2__loso__scalar_calibrated`（SC200 双教师 FedSGCA（LOSO）） | 5 | 46.6969 ± 0.5653 |
| E2.sc200.dual | `e2__iid__fedavg`（SC200 双教师 FedAvg） | 5 | 46.3282 ± 0.8881 |
| E2.sc200.dual | `source_p0`（SC200 双教师源模型） | 5 | 45.9661 ± 0.8603 |
| E2.scpp.dual | `e2__loso__iid`（SC++ 双教师 FedSGCA（LOSO iid）） | 5 | 39.1231 ± 0.7176 |
| E2.scpp.dual | `e2__loso__one_room`（SC++ 双教师 FedSGCA（LOSO 单房）） | 5 | 39.1367 ± 0.7175 |
| E2.scpp.dual | `e2__one_room__fedavg`（SC++ 双教师 单房 FedAvg） | 5 | 35.3167 ± 1.0718 |
| E2.scpp.dual | `source_p0`（SC++ 双教师源模型） | 5 | 34.3299 ± 1.0547 |
| E2.sc200.hop3d | `e2__loso__scalar_calibrated`（SC200 HOP3D FedSGCA（LOSO）） | 5 | 45.3837 ± 0.8905 |
| E2.sc200.hop3d | `e3__batch_10`（SC200 HOP3D 纯读出 batch10） | 5 | 38.7859 ± 1.1563 |
| E2.scpp.hop3d | `e2__loso__scalar_calibrated`（SC++ HOP3D FedSGCA（LOSO）） | 5 | 39.1591 ± 1.0889 |
| E2.scpp.hop3d | `e3__batch_10`（SC++ HOP3D 纯读出 batch10） | 5 | 35.7764 ± 1.3565 |
| E2.sc200.dual | `e3__batch_10`（SC200 双教师 纯读出 batch10） | 5 | 39.2470 ± 1.4120 |
| E2.scpp.dual | `e3__batch_10`（SC++ 双教师 纯读出 batch10） | 5 | 35.8145 ± 1.2748 |
| E5.sc200.fused | `e5__clean__raw_sgca`（E5 融合 Clean raw） | 5 | 46.7165 ± 0.3486 |
| E5.sc200.fused | `e5__clean__loso_gate`（E5 融合 Clean LOSO 门控） | 5 | 46.6666 ± 0.3134 |
| E2.sc200.dual | `e5__site__clean__raw_sgca`（E5 纯读出 Clean raw） | 5 | 38.5175 ± 1.4742 |
| E4.scpp.dp7 | `e4__dp_fedavg_v2__eps10`（SC++ DP-FedAvg v2 ε=10） | 5 | 32.5615 ± 1.2644 |
| E2.scpp.dual | `e4__spectral__eps10`（SC++ 二阶谱阻尼 ε=10） | 5 | 33.0300 ± 1.7749 |

### 5.2 E1/E7 静态台账（单次实测，来源：E1 运行目录与 E7 配对回执）

| 项目 | 数值 | 来源目录 |
|---|---:|---|
| SC200 全量折叠 HM / 历史 SGCA | 47.244450 / 47.244456（2 点翻转） | `sc200_cap*`、E1 汇总 |
| SC200 折叠峰值显存 / 耗时 | 1.67 GiB / 1,284 s（原版 19.61 GiB） | `e1_resource_batch` |
| SC200 十房三轮配对 | 99.20 s → 41.59 s（1.61 GiB，30/30 哈希全等） | `sc200_timing10_folded_stream_gpu5` |
| 显存硬限额 4/8/12 GiB | 312/312/312 全通（原版 0/15/46） | `sc200_cap4/8/12_folded_stream_gpu5` |
| SC++ 真流式 50 场 | 1,874.0 s → 1,217.0 s；回传 336.3 GB → 0；9.73 → 2.57 GiB | `scpp_stream_full_folded_stream_gpu7` |
| E7 冷启动包 | 240,964,457 B（原 241,961,697 B，净减 997,240 B） | `e7_pair_res74_20261201_run01` |
| E7 同卡同房序对照 | 3/3 逐字节全等；original 67.0 s / cold 24.7 s | `e7_pair_original_res74`、`e7_pair_cold_res74` |
| E7 跨历史回放 | 0/3（已归档，不作一致性证据） | `e7_bundle_replay_gpu7` |

## 6. 冻结实现 SHA-256（最终三折与主评分器）

| 文件 | SHA-256 |
|---|---|
| `query_multihead_aligned_accel.py` | `cddd9a3ae089a78912934d7ac3a8df7bf2835b6797aae7648c84c488a8e620f8` |
| `query_p1_hop3d_aligned_res75.py` | `1cf68439e15bc60aef62ba3f1fe28f6456e9908cbf10ce61e0840af49186fbaa` |
| `launch_pool_res75.py` | `ba72bc66cb55c899fe0f3a52aa7460aa90bc3766c35ed3e47e1eebd7f1237312` |
| `launch_pool_res74.py` | `694838e2f5a78a9a0f172ed23bb96da0be345f9bbee5436db312bedc448c2d4d` |
| `evaluate_multihead_matrix.py` | `6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096` |
| `evaluate_phase1_scpp_sealed_cpu.py` | `a5f1e8a0cba703036f578af0a11f08086e7bb3feef6f00fc6075b9f71469f2dd` |

## 7. 复现与边界

- 预测阶段均未读取查询标签；评分阶段每场 GT 恰好打开一次（E6 SC200 为 312 次，预测先校验 2,184 份）。
- 训练侧冻结：本清单不含任何训练改动，仅冻结权重 + 封存预测的独立评分。
- 失败件仅作审计留痕，不并入任何主表；超时折次一律以有界重跑产物为准。
- 解释器口径：GPU 侧 pointcept 环境为 Python 3.8.20；CPU 评分使用系统 Python 3。

