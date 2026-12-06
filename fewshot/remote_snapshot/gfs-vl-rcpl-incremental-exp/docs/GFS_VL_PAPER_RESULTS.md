# GFS-VL 原文结果整理

本文档整理自原文 PDF：

- `/mnt/sda1/feifei/FewShot/fewshot/GFS-VL.pdf`

目的：

1. 统一保存原文中的主要定量结果，便于后续与本地复现实验对比。
2. 避免后续重复翻 PDF 抄表。

说明：

- 以下数值均来自原文表格的版式抽取与人工整理。
- 若后续发现个别格式需要微调，应以原 PDF 表格为最终准绳。

## 1. Benchmark 统计

### Table 1. Statistics for GFS-PCS benchmarks across four datasets

| Dataset | Base | Novel | Train Scene | Val Scene | Avg Point | Avg Instance |
|---|---:|---:|---:|---:|---:|---:|
| S3DIS | 6 | 6 | 1,885 | 329 | 23,546 | 626 |
| ScanNet | 14 | 6 | 1,052 | 312 | 344,531 | 4,166 |
| ScanNet200 | 12 | 45 | 733 | 102 | 12,641 | 279 |
| ScanNet++ | 12 | 18 | 143 | 82 | 84,375 | 604 |

## 2. 主结果

### Table 2. New ScanNet200 benchmark

#### 5-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 68.70 | 39.32 | 45.51 | 50.02 |
| PIFS [4] | 28.78 | 3.82 | 9.07 | 6.71 |
| attMPTI [77] | 37.13 | 4.99 | 11.76 | 8.79 |
| COSeg [1] | 57.67 | 5.21 | 16.25 | 9.54 |
| GW [66] | 59.28 | 8.30 | 19.03 | 14.55 |
| GFS-VL (ours) | 67.57 | 31.67 | 39.23 | 43.12 |

#### 1-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 68.70 | 39.32 | 45.51 | 50.02 |
| PIFS [4] | 17.84 | 2.87 | 6.02 | 4.88 |
| attMPTI [77] | 54.84 | 3.28 | 14.14 | 6.17 |
| COSeg [1] | 47.03 | 4.03 | 13.09 | 7.42 |
| GW [66] | 55.23 | 6.47 | 16.74 | 11.56 |
| GFS-VL (ours) | 68.48 | 29.18 | 37.45 | 40.92 |

### Table 3. New ScanNet++ benchmark

#### 5-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 65.45 | 37.24 | 48.53 | 47.47 |
| PIFS [4] | 39.98 | 5.74 | 19.44 | 10.03 |
| attMPTI [77] | 55.89 | 4.19 | 24.87 | 7.78 |
| COSeg [1] | 59.34 | 6.96 | 27.91 | 12.45 |
| GW [66] | 51.35 | 11.03 | 27.16 | 18.15 |
| GFS-VL (ours) | 60.05 | 21.66 | 37.02 | 31.82 |

#### 1-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 65.45 | 37.24 | 48.53 | 47.47 |
| PIFS [4] | 36.66 | 4.95 | 17.63 | 8.71 |
| attMPTI [77] | 53.16 | 3.55 | 23.40 | 6.66 |
| COSeg [1] | 58.49 | 6.24 | 27.14 | 11.26 |
| GW [66] | 46.71 | 6.63 | 22.66 | 11.59 |
| GFS-VL (ours) | 61.39 | 19.42 | 36.21 | 29.47 |

### Table 4. Old ScanNet benchmark

#### 5-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 78.71 | 60.37 | 72.91 | 68.33 |
| attMPTI [77] | 16.31 | 3.12 | 12.35 | 5.21 |
| PIFS [4] | 35.14 | 3.21 | 25.56 | 5.88 |
| CAPL [56] | 38.22 | 14.39 | 31.07 | 20.88 |
| GW [66] | 40.18 | 18.58 | 33.70 | 25.39 |
| GFS-VL (ours) | 78.30 | 51.22 | 69.75 | 61.91 |

#### 1-shot

| Method | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Fully Supervised | 78.71 | 60.37 | 72.91 | 68.33 |
| attMPTI [77] | 12.97 | 1.62 | 9.57 | 2.88 |
| PIFS [4] | 35.80 | 2.54 | 25.82 | 4.75 |
| CAPL [56] | 38.70 | 10.59 | 30.27 | 16.53 |
| GW [66] | 40.06 | 14.78 | 32.47 | 21.55 |
| GFS-VL (ours) | 78.56 | 49.72 | 69.45 | 60.88 |

## 3. Ablation

### Table 5(a). Effect of design components

实验数据集：ScanNet200，单组 5-shot support。

| PS | AI | NB-Mix | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---|---|---:|---:|---:|---:|
|  |  |  | 65.50 | 22.30 | 31.40 | 33.28 |
| ✓ |  |  | 69.26 | 26.51 | 35.51 | 38.35 |
| ✓ | ✓ |  | 66.25 | 28.03 | 36.07 | 39.39 |
| ✓ |  | ✓ | 66.94 | 28.21 | 36.36 | 39.69 |
| ✓ | ✓ | ✓ | 67.42 | 31.81 | 39.30 | 43.22 |

### Table 5(b). Results with different 3D VLMs

| 3D VLM | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| RegionPLC [67] | 46.97 | 23.77 | 28.65 | 31.56 |
| Ours (RegionPLC) | 67.42 | 31.81 | 39.30 | 43.22 |
| Openscene [44] | 53.07 | 15.16 | 23.14 | 23.58 |
| Ours (Openscene) | 68.56 | 20.09 | 30.29 | 31.07 |

### Table 5(c). Impact of the threshold in AI

| delta | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 0.80 | 66.67 | 30.41 | 38.04 | 41.77 |
| 0.85 | 66.29 | 31.00 | 38.43 | 42.24 |
| 0.90 | 67.42 | 31.81 | 39.30 | 43.22 |
| 0.95 | 66.22 | 30.68 | 38.17 | 41.94 |

### Table 5(d). Effect of the threshold in PS

| tau | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 0.5 | 67.19 | 31.33 | 38.88 | 42.73 |
| 0.6 | 67.42 | 31.81 | 39.30 | 43.22 |
| 0.7 | 66.69 | 30.56 | 38.17 | 41.92 |
| 0.8 | 68.06 | 30.67 | 38.54 | 42.28 |

### Table 5(e). Impact of different mix blocks

| n | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| 1 | 67.40 | 27.13 | 35.61 | 38.68 |
| 2 | 67.95 | 27.71 | 36.18 | 39.36 |
| 3 | 66.94 | 28.21 | 36.36 | 39.69 |
| 4 | 67.84 | 27.80 | 36.23 | 39.44 |

### Table 5(f). Results with different backbones

| Backbone | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| PTv3 [63] | 67.42 | 31.81 | 39.30 | 43.22 |
| SCN [13] | 61.85 | 31.94 | 38.24 | 42.13 |

### Table 5(g). Comparison of mix strategies

| Mix | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| Instance Mix | 68.29 | 23.93 | 33.27 | 35.44 |
| Mix3D [39] | 68.50 | 24.80 | 34.00 | 36.42 |
| NB-Mix | 67.95 | 27.71 | 36.18 | 39.36 |

## 4. 原文中直接点名的结论性数字

这些数字不是新表格，而是正文里明确写出的提升幅度，后续写 related work / comparison 时可以直接引用。

### ScanNet200

- 在 `5-shot` 设置下，相比最接近的 baseline `GW`：
  - `HM` 提升 `28.57%`
  - `mIoU-N` 提升 `23.37%`

### ScanNet++

- 在 `1-shot` 设置下，相比 `GW`：
  - `HM` 提升 `17.88%`
  - `mIoU-N` 提升 `12.79%`

### Old ScanNet

- 在 `1-shot` 设置下：
  - `mIoU-N` 提升 `34.94%`
  - `HM` 提升 `39.33%`

## 5. 推荐用途

这个文档适合直接用于：

1. 和本地实验日志做逐表对比。
2. 往 `RCPL_METHOD_WRITEUP.md` 里补 baseline。
3. 写论文 related work / experiment section 时快速查数。
