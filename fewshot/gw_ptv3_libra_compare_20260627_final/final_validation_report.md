# frozen LiBRA-3D vs GW-PTv3 单 split 验证报告

生成时间：2026-07-01 13:20:52

## 完成状态

四个 setting 的 LiBRA 与 GW-PTv3 对照均已完成。

## 主表

| Dataset | Shot | Role | LiBRA HM | GW best HM | Gap | LiBRA GPU-h | GW GPU-h | Saving |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 5 | retrospective_best_case | 0.4280 | 0.4258 | 0.0022 | 6.697500 | 18.404444 | 0.6361 |
| ScanNet200 | 1 | formal_frozen_single_split | 0.4100 | 0.4057 | 0.0043 | 7.380278 | 9.188056 | 0.1968 |
| ScanNet++ | 5 | formal_frozen_single_split | 0.3264 | 0.3073 | 0.0191 | 11.557778 | 31.051667 | 0.6278 |
| ScanNet++ | 1 | formal_frozen_single_split | 0.2649 | 0.2909 | -0.0260 | 11.956388 | 27.538333 | 0.5658 |

## 解释边界

本实验采用每个 dataset/shot 设置一个 registration split。ScanNet200 5-shot 是已完成 splits 中的 retrospective best-case；其余三个设置为预先固定 regis1 的 formal frozen single split。该验证用于比较 setting-level 精度与候选选择成本，不证明跨 registration split 稳定性或 full5 泛化。

LiBRA-3D 结果均使用 frozen protocol，Novel-Contraction Veto 关闭；任何 posthoc/veto 结果不进入主表。
