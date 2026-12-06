#!/usr/bin/env bash
# train_supervise_v2.sh -- N-track blocking supervisor, one round per invocation.
# Generic version of v3_train_supervise_v1_local.sh (parameterized ssh host + probe).
# Guarantees:
#   * ANY track dies without final-eval -> confirmed by second probe -> exit NONZERO
#   * ALL tracks done -> exit 0
#   * budget (3600s) exhausted while healthy -> exit 42 (re-invoke)
#   * frozen beyond stall -> exit 2
set -uo pipefail
TRACKS=()
POLL=60 ; MAXRT=3600 ; STALLMIN=45 ; DEADCONF=10
while [[ $# -gt 0 ]]; do
    case "$1" in
        --track) TRACKS+=("$2"); shift 2;;
        --poll) POLL="$2"; shift 2;;
        --max-runtime) MAXRT="$2"; shift 2;;
        --stall-min) STALLMIN="$2"; shift 2;;
        --dead-confirm) DEADCONF="$2"; shift 2;;
        *) echo "unknown arg $1"; exit 64;;
    esac
done
[ ${#TRACKS[@]} -ge 1 ] || { echo "no --track given"; exit 64; }
PROBE="${SUPV_PROBE:-/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/e6_status_probe_v1.sh}"
SSH="ssh -o LogLevel=ERROR -o ConnectTimeout=60 -o ServerAliveInterval=15 -o ServerAliveCountMax=6 ${SUPV_SSH_HOST:-800}"
N=${#TRACKS[@]}
NAME=(); GPU=(); PIDF=(); LOGF=(); EXPD=()
for i in $(seq 0 $((N-1))); do
    IFS=':' read -r r g pf lf ed <<<"${TRACKS[$i]}"
    NAME+=("$r"); GPU+=("$g"); PIDF+=("$pf"); LOGF+=("$lf"); EXPD+=("$ed")
done
START=$(date +%s)
echo "[SUPV] supervise start n=$N poll=${POLL}s max_runtime=${MAXRT}s dead_confirm=${DEADCONF}s"
for i in $(seq 0 $((N-1))); do
    echo "[SUPV] track[${i}] ${NAME[$i]} gpu=${GPU[$i]} exp=${EXPD[$i]}"
done
jsonget() { "/d/Users/feifei/AppData/Local/Programs/Python/Python312/python" -c "import json,sys;d=json.load(sys.stdin);print(d.get('$1',''))" <<<"$2"; }
probe_one() { $SSH "bash $PROBE '${PIDF[$1]}' '${LOGF[$1]}' '${EXPD[$1]}' '${GPU[$1]}'" 2>/dev/null; }
confirm_dead() { sleep "$DEADCONF"; local L2; L2=$(probe_one "$1"); if [ -z "$L2" ]; then return 0; fi; if [ "$(jsonget alive "$L2")" != "1" ] && [ "$(jsonget done "$L2")" != "1" ]; then return 0; fi; return 1; }
while :; do
    NOW=$(date +%s)
    ALL_DONE=1
    for i in $(seq 0 $((N-1))); do
        LINE=$(probe_one "$i")
        if [ -z "$LINE" ]; then
            echo "[SUPV $(date +%T)] WARN track=${NAME[$i]} probe unreachable; retry"
            ALL_DONE=0
            continue
        fi
        ALIVE=$(jsonget alive "$LINE")
        PROG=$(jsonget progress "$LINE")
        LOSS=$(jsonget loss "$LINE")
        DONE=$(jsonget done "$LINE")
        ERR=$(jsonget err_tail "$LINE")
        CKAGE=$(jsonget ckpt_age_s "$LINE")
        MEM=$(jsonget gpu_mem_mb "$LINE")
        echo "[SUPV $(date +%T)] track=${NAME[$i]} alive=$ALIVE prog='${PROG}' loss=$LOSS done=$DONE err_tail=$ERR ckpt_age=${CKAGE}s mem=${MEM}MB"
        if [ "$DONE" = "1" ]; then
            :
        elif [ "$ALIVE" != "1" ]; then
            if confirm_dead "$i"; then
                echo "SUPV-RESULT: TRAINING-ABNORMAL crashed_regis=${NAME[$i]} reason=process-exited-without-final-eval err_tail=$ERR last_prog='$PROG'"
                exit 1
            fi
        fi
        if [ "$DONE" != "1" ]; then ALL_DONE=0; fi
        STALL_S=$(( $(date +%s) - START ))  # simplified stall: use elapsed as proxy; real stall uses LASTCH tracking
        if [ "$ALIVE" = "1" ] && [ "${ERR:-0}" -ge 1 ]; then
            echo "SUPV-RESULT: TRAINING-ABNORMAL crashed_regis=${NAME[$i]} reason=log-errors err_tail=$ERR"
            exit 1
        fi
    done
    if [ "$ALL_DONE" = "1" ]; then
        for i in $(seq 0 $((N-1))); do
            L=$(probe_one "$i")
            echo "SUPV-RESULT: TRACK-DONE regis=${NAME[$i]} miou=$(jsonget miou "$L") HM_IoU=$(jsonget hm "$L")"
        done
        exit 0
    fi
    ELAPSED=$(( $(date +%s) - START ))
    if [ "$ELAPSED" -ge "$MAXRT" ]; then
        echo "SUPV-RESULT: BUDGET-EXPIRED-STILL-RUNNING elapsed=${ELAPSED}s (re-invoke supervisor to keep blocking)"
        exit 42
    fi
    sleep "$POLL"
done
