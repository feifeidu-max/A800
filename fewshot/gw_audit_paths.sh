#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
echo DIRS
find "$BASE" -maxdepth 3 -type d | sort | grep -E 'gw_smoke|log_pretrain' || true
echo FILES
find "$BASE" -maxdepth 5 -type f | sort | grep -E 'checkpoint|pth|tar|log|out|json|csv|events' | head -200 || true
echo CHECKPOINT_UTIL
sed -n '1,80p' /duqifei/duqifei/fewshot/GFS-3DSeg_GWs/pretrain/utils/checkpoint_util.py
sed -n '1,80p' /duqifei/duqifei/fewshot/GFS-3DSeg_GWs/util/checkpoint_util.py
