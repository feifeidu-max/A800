# LiBRA-3D 图表复现包

这个文件夹用于复现 `main_libra3d_figreduced.tex` 中新增的四张统计图。原始 `main_libra3d` 版本不会被修改。

## 文件结构

- `make_figures.py`：Python/matplotlib 出图脚本。
- `figures/`：当前论文已使用的图表输出，包含 PDF、SVG 和 PNG 三种格式。

## 复现环境

需要 Python 3，并安装以下包：

```powershell
pip install matplotlib numpy pandas
```

脚本只使用 Python 后端绘图，不依赖 R。

## 输入数据

脚本会自动在当前文件夹及其上级目录中查找：

```text
artifacts/libra3d_audit_release/
```

主要读取以下真实实验/审计 CSV：

- `reviewer_risk_tables/main_hm_split_uncertainty.csv`
- `reviewer_risk_tables/main_hm_split_uncertainty_summary.csv`
- `reviewer_risk_tables/same_budget_router_baselines_top10.csv`
- `reviewer_risk_tables/budget_end_to_end_cost_estimate.csv`
- `route54_blind_lowtail/route54_blind_replay_audit_summary.csv`
- `route56_checkpoint_archive/route56_audit_summary.csv`
- `route57_prospective_replay/route57_audit_summary.csv`

少量用于可视化的汇总值已经在论文表格中固定，因此直接写在脚本中，例如 16-pair short/full audit、threshold perturbation、leave-one-term-out 和 staged-escalation 的汇总值。脚本不生成新实验结果。

## 如何运行

在 PowerShell 中进入本文件夹：

```powershell
cd D:\Ai\a800\gfs-vl-official\paper_ieee_label_free_router_fig_reduced\figure_reproduction_package
python make_figures.py
```

运行后会覆盖生成：

- `figures/fig_results_summary.pdf/.svg/.png`
- `figures/fig_budget_allocation.pdf/.svg/.png`
- `figures/fig_router_stress.pdf/.svg/.png`
- `figures/fig_replay_boundary.pdf/.svg/.png`

## 如何同步到论文

论文当前使用的图片位于：

```text
D:\Ai\a800\gfs-vl-official\paper_ieee_label_free_router_fig_reduced\figures
```

如果在复现包中重新出图并确认无误，可以把 `figure_reproduction_package\figures` 中对应的 `fig_*.pdf` 复制回论文目录的 `figures` 文件夹，然后重新编译：

```powershell
cd D:\Ai\a800\gfs-vl-official\paper_ieee_label_free_router_fig_reduced
pdflatex -interaction=nonstopmode -halt-on-error main_libra3d_figreduced.tex
bibtex main_libra3d_figreduced
pdflatex -interaction=nonstopmode -halt-on-error main_libra3d_figreduced.tex
pdflatex -interaction=nonstopmode -halt-on-error main_libra3d_figreduced.tex
```

## 图表含义

- `fig_results_summary`：主结果 HM gain、split-level paired deltas、20 个 routed split 的 action-family 分布。
- `fig_budget_allocation`：16-pair short/full audit、描述性 rank agreement、normalized training-run cost reduction。
- `fig_router_stress`：same-budget label-free router 对比、threshold perturbation、leave-one-term-out audit。
- `fig_replay_boundary`：post-freeze blind/prospective replay、false-negative boundary、audit-only staged escalation。

## 注意事项

- 所有 HM/IoU 相关数值均来自已有 CSV 或论文中已经固定的 audit 表，不可把这些图理解为新增实验。
- short/full HM 和 staged escalation 都是 audit-only analysis，不是 deployable router 的输入。
- `PDF` 适合 LaTeX 插图，`SVG` 适合后续矢量编辑，`PNG` 适合快速预览。
