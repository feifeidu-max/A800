# A800 工作区备份（feifeidu-max/A800）

本仓库是 A800 服务器与本地工作区 `C:\Ai\a800` 的**代码/文档/小结果文件**备份，用于服务器或本地机器故障后的快速恢复。备份由 `make_local_backup_20261206.py` 在 2026-12-06 生成，保留原始相对路径。

## 内容范围

- **包含**：Python 脚本、Shell 脚本、Markdown 报告与蓝图、JSON/JSONL 小结果、CSV 小结果、YAML/TOML/INI 配置、少量 C/C++/CUDA 源码。
- **规模**：20,472 个文件，约 397 MB（以仓库提交为准）。
- **重点目录**：
  - `新方法/双教师/PDCAT扩刊/HCIS目标计划/`：HCIS 扩刊全部实盘脚本、封盘审计清单、冻结结果表（`FROZEN_RESULTS_20261202.csv/.json`、`FINAL_AUDIT_MANIFEST_20261202.md`、`PAPER_TABLES_20261202.json`）。
  - `新方法/双教师/工作二_TTA/`：TTA 实验代码与小体积实验记录（不含权重与 npz）。
  - `新方法/` 根目录：GFS-VL / GeoPurify / Open3DIS 相关计划与报告。

## 明确排除（避免泄密、超限与不可恢复内容）

1. **模型权重与大数据**：`*.pth *.pt *.ckpt *.safetensors *.npz *.npy *.gz *.zip *.7z *.xz *.partial`。
2. **PDF、图片、网页快照**：`*.pdf *.png *.jpg *.svg *.html` 等。
3. **凭据与浏览器会话**：`overleaf_work/`、`*cookie* *token* *secret* *credential* *password* *.pem *.key id_rsa*`、浏览器/绘图软件的 profile 目录。
4. **未投稿论文目录**：`ICASSP2027投稿/`、`HCIS2026投稿/`、`PTCAD投稿/`、`PDCAT扩刊/HCIS_FedFold3D_Manuscript_20261201/`、`论文准备/`。
5. **超过阈值的结果文件**：单个 JSON/CSV > 10 MB（17 个，最大 330 MB），清单见 `BACKUP_STATS.json` 的 `skipped_over_size`。

`BACKUP_STATS.json` 记录了逐扩展名文件数、被跳过的密钥命中（1 个为备份脚本自身，已手工放回）与超限文件清单。

## 恢复方式

```bash
git clone git@github.com:feifeidu-max/A800.git
# 或（需要 HTTPS 凭据）
git clone https://github.com/feifeidu-max/A800.git
```

- 代码直接可用；实验封盘数据从 `FROZEN_RESULTS_20261202.csv` 与 `PAPER_TABLES_20261202.json` 读取。
- 服务器侧原始实验目录为 `/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP`（通过 `ssh a800` 访问）。
- 模型权重与 npz 不在仓库内，需从服务器 `/chencen005` 或原始下载源恢复。

## 注意

- 该 GitHub 仓库当前为 **public**；如需保密请改为 private（Settings → General → Danger Zone → Change visibility）。
- 本仓库是快照，不替代服务器上的封存原件；更新备份时重新运行 `make_local_backup_20261206.py`（修改 `DST` 后）再提交。
