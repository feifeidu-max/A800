#!/usr/bin/env bash
# Local blocking supervisor for one remote anchor-readout run (single track).
# Exit contract: 0 = sealed, 1 = failed/died, 2 = stalled (frozen), 255 = ssh drop.
# 42 = budget expired while healthy (wrapper re-enters).
set -u
REMOTE=/chencen005/users/duqifei/work2_anchor_readout_20261111_v1
PROBE_REMOTE=/tmp/w2anchor_stage0/probe_anchor.sh
RUN=""; JOB=""; GPU=7; BUDGET=3600; POLL=60; STALL_MIN=45

while [ $# -gt 0 ]; do
  case "$1" in
    --run) RUN="$2"; shift 2 ;;
    --job) JOB="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --budget) BUDGET="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --stall-min) STALL_MIN="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 1 ;;
  esac
done
[ -n "$RUN" ] || { echo "need --run" >&2; exit 1; }
[ -n "$JOB" ] || JOB="$RUN"

rd="$REMOTE/runs/$RUN"
pidf="$REMOTE/jobs/$JOB/pid"
log="$REMOTE/jobs/$JOB/driver.log"

start=$(date +%s)
last_prog=""; last_prog_change=$start
consec_ssh_fail=0
dead_seen=0

while true; do
  out=$(ssh -o ConnectTimeout=20 a800 "bash $PROBE_REMOTE '$rd' '$pidf' '$log' $GPU" 2>/dev/null)
  rc=$?
  if [ $rc -ne 0 ] || [ -z "$out" ]; then
    consec_ssh_fail=$((consec_ssh_fail+1))
    echo "[$(date +%H:%M:%S)] 探针连接失败（第 $consec_ssh_fail 次）"
    if [ $consec_ssh_fail -ge 5 ]; then echo "SSH 持续失败"; exit 255; fi
    sleep "$POLL"; continue
  fi
  consec_ssh_fail=0
dead_seen=0

  get() { printf '%s' "$out" | sed -n "s/.*\"$1\": *\"\{0,1\}\([^,\"}]*\)\"\{0,1\}.*/\1/p"; }
  alive=$(get alive); state=$(get state)
  done_n=$(get done); total_n=$(get total); cur=$(get current)
  el=$(get stage_elapsed)
  err=$(get err_tail)
  u=$(get gpu_util); mu=$(get mem_used); mt=$(get mem_total); mf=$(get mem_free)

  now=$(date +%s)
  wall=$(( now - start ))

  if [ "$state" = "sealed" ]; then
    echo "[$(date +%H:%M:%S)] 完成：$RUN 已封存 | 监督用时 $((wall/60))分$((wall%60))秒 | GPU${GPU} ${u}% | 显存 ${mu}/${mt} MiB"
    exit 0
  fi
  if [ "$state" = "failed" ]; then
    echo "[$(date +%H:%M:%S)] 异常：$RUN 失败 | GPU${GPU} ${u}% | 显存 ${mu}/${mt} MiB | 日志尾部错误行 ${err}"
    exit 1
  fi
  if [ "$alive" != "1" ]; then
    # A process can exit microseconds before seal.json lands; allow a short grace.
    dead_seen=$((dead_seen+1))
    if [ "$dead_seen" -lt 4 ]; then
      echo "[$(date +%H:%M:%S)] 进程已退出，等待终态标记写入（第 ${dead_seen}/3 次）"
      sleep "$POLL"
      continue
    fi
    if ssh -o ConnectTimeout=20 a800 "grep -aq 'complete' '$(dirname "$log")/driver.log' 2>/dev/null"; then
      echo "[$(date +%H:%M:%S)] 进程已结束且日志报告 complete，但未找到 seal.json，需人工核查（$RUN）"
    else
      echo "[$(date +%H:%M:%S)] 异常：进程已退出、无封存标记且日志未报完成（$RUN）"
    fi
    exit 1
  fi
  dead_seen=0

  if [ "$total_n" -gt 0 ] 2>/dev/null; then
    pct=$(python -I -B -c "print('%.1f' % (100.0*$done_n/$total_n))" 2>/dev/null || echo "?")
    if [ "$done_n" -gt 0 ] 2>/dev/null && [ -n "$el" ] && [ "$el" != "" ]; then
      eta=$(python -I -B -c "
e=float('$el'); d=$done_n; t=$total_n
print('%d分%02d秒' % divmod(int(e/d*(t-d)), 60)) if d>0 else print('估算中')" 2>/dev/null || echo "估算中")
    else
      eta="估算中"
    fi
    prog_txt="已完成 $done_n/$total_n（${pct}%）| 当前 $cur"
  else
    eta="估算中"
    prog_txt="结构化进度未写出（该阶段不逐块上报）"
  fi

  pct_mem=$(python -I -B -c "
try: print('%.1f' % (100.0*$mu/$mt))
except Exception: print('?')" 2>/dev/null || echo "?")
  free_gib=$(python -I -B -c "
try: print('%.2f' % ($mf/1024.0))
except Exception: print('?')" 2>/dev/null || echo "?")

  echo "[$(date +%H:%M:%S)] $prog_txt | 已用 $((wall/60))分$((wall%60))秒 | 剩余约 $eta | GPU${GPU} ${u}% | 显存 ${mu}/${mt} MiB（${pct_mem}%），余 ${free_gib} GiB"

  if [ -n "$prog_txt" ] && [ "$prog_txt" != "$last_prog" ]; then last_prog="$prog_txt"; last_prog_change=$now; fi
  if [ $(( (now - last_prog_change) / 60 )) -ge "$STALL_MIN" ] && [ "$total_n" -gt 0 ] 2>/dev/null; then
    echo "进度停滞超过 ${STALL_MIN} 分钟"; exit 2
  fi
  if [ "$wall" -ge "$BUDGET" ]; then
    echo "[$(date +%H:%M:%S)] 监督预算到期，任务仍健康，重入"
    exit 42
  fi
  sleep "$POLL"
done
