#!/bin/bash
# Re-entrant blocking supervisor for a multi-job wave: counts sealed output dirs.
# FINAL exit codes only: 0 = all jobs sealed, 1 = any job failed, 2 = frozen.
set -u

N=/chencen005/users/duqifei/work2_decision_repair_20261111_v2
PATTERN="${SUPV_PATTERN:-*_c24_evaluate3_s*_a1}"
TOTAL="${SUPV_TOTAL:-4}"
LABEL="${SUPV_LABEL:-评价}"
POLL="${SUPV_POLL:-60}"
BUDGET="${SUPV_BUDGET:-3300}"

MARK="/tmp/supv_wave_$(echo "$PATTERN" | tr -c 'a-zA-Z0-9' '_').start"
[ -f "$MARK" ] || date +%s > "$MARK"
START=$(cat "$MARK")
FAILS=0

while true; do
  ROUND_START=$(date +%s)
  while true; do
    RAW=$(ssh -o ConnectTimeout=25 -o BatchMode=yes a800 "
      S=0; T=0
      for d in $N/runs/$PATTERN; do
        [ -d \"\$d\" ] || continue
        [ -f \"\$d/seal.json\" ] && S=\$((S+1))
        [ -f \"\$d/terminal.json\" ] && T=\$((T+1))
      done
      G=\$(nvidia-smi -i 7 --query-gpu=utilization.gpu,memory.used,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null || echo 'NA,NA,NA,NA')
      echo \"\$S|\$T|\$G\"
    " 2>/dev/null)

    if [ -z "${RAW:-}" ]; then
      FAILS=$((FAILS + 1))
      if [ "$FAILS" -ge 12 ]; then
        echo "[$(date +%H:%M:%S)] 监督中断：连续 ${FAILS} 次未连上服务器 | 终态 2"
        exit 2
      fi
      sleep "$POLL"
      continue
    fi
    FAILS=0

    SEAL=$(echo "$RAW" | cut -d'|' -f1)
    TERM=$(echo "$RAW" | cut -d'|' -f2)
    GPU=$(echo "$RAW" | cut -d'|' -f3)
    NOW=$(date +%s)
    ELAPSED=$((NOW - START))
    PCT=$(awk -v d="$SEAL" -v t="$TOTAL" 'BEGIN{ printf "%.1f", 100*d/t }')
    if [ "$SEAL" -gt 0 ] && [ "$ELAPSED" -gt 0 ]; then
      ETA=$(awk -v d="$SEAL" -v t="$TOTAL" -v e="$ELAPSED" 'BEGIN{
        r=d/e; if (r<=0) {print "估算中"; exit}
        s=(t-d)/r; if (s<0) s=0; printf "约 %d分%02d秒", int(s/60), int(s)%60 }')
    else
      ETA="估算中"
    fi
    U=$(echo "$GPU" | cut -d',' -f1); MU=$(echo "$GPU" | cut -d',' -f2)
    MT=$(echo "$GPU" | cut -d',' -f3); MF=$(echo "$GPU" | cut -d',' -f4)
    if [ "$MU" = "NA" ]; then MEM="未取得"; else
      MEM=$(awk -v u="$MU" -v t="$MT" -v f="$MF" 'BEGIN{ printf "%.2f/%.2f GiB（%.1f%%），余 %.2f GiB", u/1024, t/1024, 100*u/t, f/1024 }')
    fi
    EL=$(printf "%d分%02d秒" $((ELAPSED / 60)) $((ELAPSED % 60)))

    if [ "$SEAL" -ge "$TOTAL" ]; then
      echo "[$(date +%H:%M:%S)] ${LABEL} ${SEAL}/${TOTAL}（100%） | 已用 ${EL} | GPU7 ${U}% | 显存 ${MEM} | 完成"
      exit 0
    fi
    if [ "$TERM" -gt 0 ]; then
      echo "[$(date +%H:%M:%S)] ${LABEL} 失败 ${TERM} 个作业（已完成 ${SEAL}/${TOTAL}，${PCT}%） | 已用 ${EL} | 终态 1"
      exit 1
    fi
    echo "[$(date +%H:%M:%S)] ${LABEL} ${SEAL}/${TOTAL}作业（${PCT}%） | 已用 ${EL} | 剩余 ${ETA} | GPU7 ${U}% | 显存 ${MEM}（整卡）"
    sleep "$POLL"
    if [ $(( $(date +%s) - ROUND_START )) -ge "$BUDGET" ]; then break; fi
  done
done
