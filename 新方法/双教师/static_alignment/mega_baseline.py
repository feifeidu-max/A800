#!/usr/bin/env python3
"""
统一基线调度（勘误后 2026-08-20）：一次性把两个"原生 AI 恒开 + vanilla PS"基线 full5 全部挂起。
队列（FIFO，3 GPU 0-2）：
  s0g_baseline r1..r5 (GFS-VL, 20ep/regis, ~2h each)
  s0h_baseline r1..r5 (HOP3D, 80ep/regis, ~16h each)
当某 GPU 上 cell 的日志出现 "Eval result: Final" 即释放该 GPU 并排下一个。
画布：/chencen005/users/duqifei/mega_baseline_manifest.json
"""
import os, time, json, subprocess

ROOT = "/duqifei/duqifei/fewshot"
LDR = "/tmp/run_baseline_cell.sh"
MAN = "/chencen005/users/duqifei/mega_baseline_manifest.json"

QUEUE = [("s0g_baseline", r) for r in range(1, 6)] + \
        [("s0h_baseline", r) for r in range(1, 6)]

def rid(fam, r):
    return "%s_regis%d_20260820" % (fam, r)

def any_log(rid):
    d = "%s/logs/%s" % (ROOT, rid)
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith(rid + ".train") and f.endswith(".out")]

def is_done(rid):
    for p in any_log(rid):
        with open(p, encoding="utf-8", errors="ignore") as f:
            if "Eval result: Final" in f.read():
                return True
    return False

def stale(rid, age=1800):
    ls = any_log(rid)
    return bool(ls) and (time.time() - max(os.path.getmtime(p) for p in ls)) > age and not is_done(rid)

def main():
    gpu = {0: None, 1: None, 2: None}
    queue = list(QUEUE)
    launched, failed, start = set(), set(), time.time()
    print("mega-baseline queue:", queue, flush=True)
    while queue:
        time.sleep(90)
        for g in (0, 1, 2):
            cur = gpu[g]
            if cur is not None and is_done(cur):
                print("[free %s] %s done" % (g, cur), flush=True); gpu[g] = None
            if cur is not None and stale(cur):
                print("[free %s] %s stale/dead" % (g, cur), flush=True); failed.add(cur); gpu[g] = None
            if gpu[g] is None and queue:
                fam, r = queue.pop(0)
                if (fam, r) in launched:
                    continue
                launched.add((fam, r))
                run = rid(fam, r)
                if is_done(run):
                    print("[skip] %s done" % run, flush=True); gpu[g] = None; continue
                print("[launch] %s -> gpu %s (left=%d)" % (run, g, len(queue)), flush=True)
                res = subprocess.run(["bash", LDR, fam, str(r), str(g)], capture_output=True, text=True)
                print("  rc=%s %s" % (res.returncode, res.stdout.strip()[:200]), flush=True)
                gpu[g] = run
        json.dump({"started_at": start, "gpu": gpu, "queue_left": queue,
                   "launched": sorted(launched), "failed": sorted(failed)},
                  open(MAN, "w"), indent=1)
    print("mega-baseline complete", flush=True)

if __name__ == "__main__":
    main()