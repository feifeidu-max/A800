# PDCAT annotation/cost audit — partial artifact package

Status: **partial**. Copied read-only from the A800 server on 2026-11-09 for the PDCAT camera-ready review of annotation budget and offline cost claims. This package is for inspection only; do not execute the copied code.

## What this package supports

- The 5-shot support lists contain 225 class-scene registration lines per fold (225 unique paths, 0 duplicates); the 1-shot lists contain 45 lines per fold (45 unique paths).
- Five anchor banks exist, each 873,725,126 +/- 50 bytes (`du -sb`), i.e. 873.7 MB decimal / 4.37 GB for five.
- Each bank directory holds 1,202 entries = 1,201 scene npz + `manifest.json`; the manifests declare `n_scenes=1201`, `total_points=174,350,109`, and for regis1 `anchor_points=4,117,620`.
- The manifest `label_provenance` declares RegionPLC/Open3DIS "prediction fields only", `validation_gt_used=false`, `novel_full_train_gt_used=false`. It does **not** declare the support-scene full-GT use in calibration; the calibration JSON is bound only by `calibration_sha256`.

## Contents

| Path | Contents |
|---|---|
| `support_lists/` | `sc200_regis_5_{10,20,30,40,50}.txt` (225 lines each) and `sc200_regis_1_{10,20,30,40,50}.txt` (45 lines each) |
| `calibration_v2/` | 5-shot calibration tables `regis1..5.json` |
| `calibration_v2_k1fix/` | 1-shot calibration tables `regis1..5.json` |
| `banks_manifest/regis{1..5}/manifest.json` | per-fold anchor-bank manifests (184,409 bytes each) |
| `configs/` | `work2/cfg_regis1..5.py`, `f2_anchor_v2a12_k1_regis{1..5}_k1calib_20260920.py`, `f2_anchor_v2a12_k5_regis2_20260828.py`, `open3dis_fc2scannet200_v3.yaml` |
| `audit/` | `audit_train_rerun_20260911.json/.log`, `support_only_H.py/.json`, `chk_h.py`, `chk_h2.py`, `anchor_stats.py`, `anchor_stats_v2c.json`, `supH.log`, `anchor.log` |
| `scripts/` | `calibrate_f2_crossfit_v2_isotonic.py`, `calibrate_f2_crossfit_pp_v2.py`, `build_dual_teacher_anchor_targets_v4.py`, `build_dual_teacher_anchor_targets_pp_v1.py`, `dump_regionplc_train_keyed_v1.py`, `dump_regionplc_train_keyed_pp_v1.py` |
| `manifest.json` | per-file bytes and sha256 inventory (53 files) |
| `measurements.json` | structured measurements and unverified items |

## Not copied

- `hop3d_extensions.py`, `gfs_class_space_v4.py`, `gfs_class_space_pp.py` — the scp channel closed while transferring these three; they remain only on the server. **Partial gap.**
- Teacher weights (`sparseunet32_636.pth`, 120,892,450 bytes; phase-1 `model_best.pth`), dataset caches, and credentials were intentionally not copied.

## Known unknowns

- Open3DIS checkpoint path and model config.
- CLIP text-tower identity / projection parameter file (projection is only reproducible through `extract_3d_vlm_proto` in the HOP3D trainer).
- Teacher inference wall time and GPU/hardware log.
- Definition of the 86.7M valid points (the only located Open3DIS count is 146,710,897 in `audit_train_open3dis.log`).
- ~30 s bank build time (no timing log).
- Which scene is absent from the 1,200-scene audit while bank/manifest has 1,201.
