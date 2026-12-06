_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1_rcpl_cqg_v3_base_singleton_guard.py"]

# Route46: same universal rule as ScanNet200. Keep the analytic support signal
# weak so it can add a new candidate without erasing the strong 1-shot ScanNet++
# calibration behavior already found by LFER.
train = dict(type="GFS_VL_RCPL_LowRisk_LPFA_Trainer")

regis_train_list = ["regis1"]
lpfa_align_weight = 0.005
lpfa_max_points = 8192
lowrisk_lpfa_singleton_only = True
