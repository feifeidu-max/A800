#!/usr/bin/env bash
# One-shot read-only probe for one anchor-readout run. Prints exactly one JSON line.
# usage: probe_anchor.sh RUN_DIR PIDFILE LOGFILE GPU_INDEX
set -u
run="$1"; pidfile="$2"; log="$3"; gpu="$4"

pid=$(cat "$pidfile" 2>/dev/null | tr -d '[:space:]')
alive=0
if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then alive=1; fi

if [ -f "$run/seal.json" ]; then state=sealed
elif [ -f "$run/terminal.json" ]; then state=failed
else state=running; fi

prog_done=-1; prog_total=-1; prog_cur=""
if [ -f "$run/progress.json" ]; then
  line=$(head -c 4000 "$run/progress.json" | tr -d '\n')
  prog_done=$(printf '%s' "$line" | sed -n 's/.*"complete": *\([0-9]*\).*/\1/p')
  prog_total=$(printf '%s' "$line" | sed -n 's/.*"total": *\([0-9]*\).*/\1/p')
  prog_cur=$(printf '%s' "$line" | sed -n 's/.*"current": *"\([^"]*\)".*/\1/p')
  prog_el=$(printf '%s' "$line" | sed -n 's/.*"elapsed": *\([0-9.eE+-]*\).*/\1/p')
else
  prog_el=""
fi

errtail=$(tail -c 200000 "$log" 2>/dev/null | grep -acE 'Traceback|CUDA out of memory|RuntimeError')

gpu_line=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.used,memory.total,memory.free \
           --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
u=$(printf '%s' "$gpu_line" | cut -d, -f1)
mu=$(printf '%s' "$gpu_line" | cut -d, -f2)
mt=$(printf '%s' "$gpu_line" | cut -d, -f3)
mf=$(printf '%s' "$gpu_line" | cut -d, -f4)

printf '{"pid":"%s","alive":%s,"state":"%s","done":%s,"total":%s,"current":"%s","stage_elapsed":"%s","err_tail":%s,"gpu_util":"%s","mem_used":"%s","mem_total":"%s","mem_free":"%s"}\n' \
  "${pid:-}" "$alive" "$state" "${prog_done:-}" "${prog_total:-}" "${prog_cur:-}" "${prog_el:-}" \
  "${errtail:-0}" "${u:-NA}" "${mu:-NA}" "${mt:-NA}" "${mf:-NA}"
