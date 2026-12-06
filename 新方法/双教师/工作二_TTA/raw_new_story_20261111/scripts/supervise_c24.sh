#!/bin/bash
# Re-entrant blocking supervisor for the C24 stage-2 predict/evaluate remainder.
# FINAL exit codes only: 0 = job completed, 1 = job failed, 2 = frozen/unrecoverable.
# rc=42 (budget spent, healthy) and rc=255 (ssh transient) are consumed inside.
set -u

N=/chencen005/users/duqifei/work2_decision_repair_20261111_v2
KEY="${SUPV_KEY:-scpp_k5_r1}"
SEED="${SUPV_SEED:-20261107}"
SCOPE="${SUPV_SCOPE:-c24}"
STAGE="${SUPV_STAGE:-predict3}"
TOTAL="${SUPV_TOTAL:-24}"
POLL="${SUPV_POLL:-60}"
BUDGET="${SUPV_BUDGET:-3300}"

OUT="$N/runs/${KEY}_${SCOPE}_${STAGE}_s${SEED}_a1"
MARK="/tmp/supv_${STAGE}_${KEY}_${SCOPE}_${SEED}.start"
[ -f "$MARK" ] || date +%s > "$MARK"
START=$(cat "$MARK")
FAILS=0

while true; do
  ROUND_START=$(date +%s)
  while true; do
    RAW=$(ssh -o ConnectTimeout=25 -o BatchMode=yes a800 "
      S=0; T=0
      [ -f '$OUT/seal.json' ] && S=1
      [ -f '$OUT/terminal.json' ] && T=1
      C=\$(ls '$OUT/predictions/'*.npz 2>/dev/null | wc -l)
      P=\$(pgrep -f 'code_v3/${STAGE}\.py.*--out-dir $OUT' 2>/dev/null | head -1)
      E=''; [ -n \"\$P\" ] && E=\$(ps -o etime= -p \$P 2>/dev/null | tr -d ' ')
      G=\$(nvidia-smi -i 7 --query-gpu=utilization.gpu,memory.used,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null || echo 'NA,NA,NA,NA')
      echo \"\$S|\$T|\$C|?\${E:-none}|\$G\"
    " 2>/dev/null)

    if [ -z "${RAW:-}" ]; then
      FAILS=$((FAILS + 1))
      if [ "$FAILS" -ge 12 ]; then
        echo "[$(date +%H:%M:%S)] 监督中断：连续 ${FAILS} 次未能连上服务器 | 终态 2"
        exit 2
      fi
      sleep "$POLL"
      continue
    fi
    FAILS=0

    SEAL=$(echo "$RAW" | cut -d'|' -f1)
    TERM=$(echo "$RAW" | cut -d'|' -f2)
    DONE=$(echo "$RAW" | cut -d'|' -f3)
    ETIME=$(echo "$RAW" | cut -d'|' -f4)
    GPU=$(echo "$RAW" | cut -d'|' -f5)

    NOW=$(date +%s)
    ELAPSED=$((NOW - START))
    PCT=$(awk -v d="$DONE" -v t="$TOTAL" 'BEGIN{ if (t>0) printf "%.1f", 100*d/t; else printf "0.0" }')
    if [ "$DONE" -gt 0 ] && [ "$ELAPSED" -gt 0 ]; then
      ETA=$(awk -v d="$DONE" -v t="$TOTAL" -v e="$ELAPSED" 'BEGIN{
        r=d/e; if (r<=0) {print "估算中"; exit}
        s=(t-d)/r; if (s<0) s=0
        printf "约 %d分%02d秒", int(s/60), int(s)%60 }')
    else
      ETA="估算中"
    fi
    U=$(echo "$GPU" | cut -d',' -f1)
    MU=$(echo "$GPU" | cut -d',' -f2)
    MT=$(echo "$GPU" | cut -d',' -f3)
    MF=$(echo "$GPU" | cut -d',' -f4)
    if [ "$MU" = "NA" ]; then
      MEM="未取得"
    else
      MEM=$(awk -v u="$MU" -v t="$MT" -v f="$MF" 'BEGIN{
        printf "%.2f/%.2f GiB（%.1f%%），余 %.2f GiB", u/1024, t/1024, 100*u/t, f/1024 }')
    fi
    EL=$(printf "%d分%02d秒" $((ELAPSED / 60)) $((ELAPSED % 60)))

    if [ "$SEAL" = "1" ]; then
      echo "[$(date +%H:%M:%S)] ${STAGE} ${KEY} ${SCOPE} 完成 ${DONE}/${TOTAL}（100%） | 已用 ${EL} | GPU7 ${U}% | 显存 ${MEM} | 完成"
      exit 0
    fi
    if [ "$TERM" = "1" ]; then
      echo "[$(date +%H:%M:%S)] ${STAGE} ${KEY} ${SCOPE} 失败 ${DONE}/${TOTAL}（${PCT}%） | 已用 ${EL} | 终态 1"
      exit 1
    fi
    if [ "${ETIME}" = "none" ] && [ "$DONE" -lt "$TOTAL" ]; then
      echo "[$(date +%H:%M:%S)] ${STAGE} ${KEY} ${SCOPE} ${DONE}/${TOTAL}（${PCT}%） | 已用 ${EL} | 剩余 ${ETA} | GPU7 ${U}% | 显存 ${MEM} | 进程未见，确认中"
      sleep 20
      RAW2=$(ssh -o ConnectTimeout=25 -o BatchMode=yes a800 "S=0; [ -f '$OUT/seal.json' ] && S=1; T=0; [ -f '$OUT/terminal.json' ] && T=1; C=\$(ls '$OUT/predictions/'*.npz 2>/dev/null | wc -l); echo \"\$S|\$T|\$C\"" 2>/dev/null)
      if [ "$(echo "$RAW2" | cut -d'|' -f1)" != "1" ] && [ "$(echo "$RAW2" | cut -d'|' -f2)" != "1" ]; then
        echo "[$(date +%H:%M:%S)] ${STAGE} ${KEY} ${SCOPE} 进程已退出且无封存/失败标记 | 终态 2"
        exit 2
      fi
      continue
    fi

    echo "[$(date +%H:%M:%S)] 预测 ${DONE}/${TOTAL}场景（${PCT}%） | 已用 ${EL} | 剩余 ${ETA} | GPU7 ${U}% | 显存 ${MEM}（整卡）"
    sleep "$POLL"

    if [ $(( $(date +%s) - ROUND_START )) -ge "$BUDGET" ]; then
      break
    fi
  done
done
