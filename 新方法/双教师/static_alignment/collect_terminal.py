import sys, os, json
def collect(run_id, out=None):
    p = "/duqifei/duqifei/fewshot/logs/%s/%s.train.out" % (run_id, run_id)
    if not os.path.isfile(p):
        return {"run_id": run_id, "error": "no log"}
    txt = open(p, encoding="utf-8", errors="ignore").read()
    res = {"run_id": run_id, "has_final": False, "final": [], "lines": len(txt.splitlines())}
    for l in txt.splitlines():
        if "Eval result: Final" in l:
            res["has_final"] = True
            res["final"].append(l[:300])
    if os.path.isfile("/duqifei/duqifei/fewshot/logs/%s" % run_id): pass
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res

if __name__ == "__main__":
    run_id = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(collect(run_id, out), indent=1, ensure_ascii=False))