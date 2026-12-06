#!/usr/bin/env python3
"""Read-only archive of the ten ScanNet++ training logs (`train.log`).

For each scpp registration the script reads exactly
`original_config_path.parent/train.log`, hashes it in the same pass that
collects the requested evidence lines, and records the anchor-target manifest
path taken from the same original config.  No backups, no other logs, no
torch/GPU, no remote writes.  The SSH call is retried at most three times.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "实验记录/20261109_scannetpp_audit/source_history_attempt1.json"
ROOT = "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109"

EXPECTED = {
    "scpp_k1_r1": 31.97, "scpp_k1_r2": 32.07, "scpp_k1_r3": 32.56,
    "scpp_k1_r4": 31.74, "scpp_k1_r5": 29.17,
    "scpp_k5_r1": 34.65, "scpp_k5_r2": 35.97, "scpp_k5_r3": 34.51,
    "scpp_k5_r4": 33.44, "scpp_k5_r5": 33.47,
}

REMOTE = r'''
import ast, hashlib, json, os, re, time
from pathlib import Path

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
LEDGER = ROOT / "plans_v1/source_ledger.json"
EXPECTED = {
 "scpp_k1_r1": 31.97, "scpp_k1_r2": 32.07, "scpp_k1_r3": 32.56,
 "scpp_k1_r4": 31.74, "scpp_k1_r5": 29.17,
 "scpp_k5_r1": 34.65, "scpp_k5_r2": 35.97, "scpp_k5_r3": 34.51,
 "scpp_k5_r4": 33.44, "scpp_k5_r5": 33.47,
}
EPOCH = re.compile(r"(?i)(epoch\s*0*80\b|\[80/80\]|\b80/80\b)")
MI = re.compile(r"mIoU\s*:\s*([0-9]+(?:\.[0-9]+)?)")
BASE = re.compile(r"BASE_IoU\s*:\s*([0-9]+(?:\.[0-9]+)?)")
NOVEL = re.compile(r"NOVEL_IoU\s*:\s*([0-9]+(?:\.[0-9]+)?)")
HM = re.compile(r"HM_IoU\s*:\s*([0-9]+(?:\.[0-9]+)?)")
KEEP = 5


def sha(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso(path):
    value = os.stat(str(path))
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(value.st_mtime))


def scan(path):
    digest = hashlib.sha256()
    size = 0
    lineno = 0
    buffer = b""
    counts = {"epoch80": 0, "saving": 0, "saving_last": 0, "testing": 0, "eval_final": 0}
    kept = {"epoch80": [], "saving": [], "testing": [], "eval_final": []}

    def inspect(text, number):
        low = text.lower()
        if EPOCH.search(text):
            counts["epoch80"] += 1
            kept["epoch80"].append([number, text])
        if "saving checkpoint" in low:
            counts["saving"] += 1
            kept["saving"].append([number, text])
            if "last" in low:
                counts["saving_last"] += 1
        if "testing on" in low:
            counts["testing"] += 1
            kept["testing"].append([number, text])
        if "eval result: final" in low:
            counts["eval_final"] += 1
            kept["eval_final"].append([number, text])

    with open(str(path), "rb") as stream:
        while True:
            chunk = stream.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            buffer += chunk
            lines = buffer.split(b"\n")
            buffer = lines.pop()
            for raw in lines:
                lineno += 1
                inspect(raw.decode("utf-8", "replace").rstrip("\r"), lineno)
    if buffer:
        lineno += 1
        inspect(buffer.decode("utf-8", "replace").rstrip("\r"), lineno)
    for name in kept:
        if len(kept[name]) > KEEP:
            kept[name] = kept[name][-KEEP:]

    def grab(text, pattern):
        match = pattern.search(text)
        return float(match.group(1)) if match else None

    parsed = None
    if kept["eval_final"]:
        number, text = kept["eval_final"][-1]
        parsed = {"line": number, "text": text, "mIoU": grab(text, MI), "BASE_IoU": grab(text, BASE),
                  "NOVEL_IoU": grab(text, NOVEL), "HM_IoU": grab(text, HM)}
    hm_lines = [item for item in kept["eval_final"] if "HM_IoU" in item[1]]
    latest_hm = None
    if hm_lines:
        number, text = hm_lines[-1]
        latest_hm = {"line": number, "text": text, "mIoU": grab(text, MI), "BASE_IoU": grab(text, BASE),
                     "NOVEL_IoU": grab(text, NOVEL), "HM_IoU": grab(text, HM)}
    saving_last = [item for item in kept["saving"] if "last" in item[1].lower()]
    final_lines = {
        "epoch80": kept["epoch80"][-1] if kept["epoch80"] else None,
        "saving_last": saving_last[-1] if saving_last else None,
        "testing_on": kept["testing"][-1] if kept["testing"] else None,
        "eval_miou": hm_lines[-1] if hm_lines else None,
    }
    return {"sha256": digest.hexdigest(), "bytes": size, "lines": lineno,
            "counts": counts, "kept_tail": kept, "final_lines": final_lines,
            "latest_eval_final": parsed, "latest_hm_final": latest_hm}


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {kw.arg: literal(kw.value) for kw in node.keywords}
    if isinstance(node, ast.Dict):
        return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.Tuple, ast.List)):
        values = [literal(item) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    return ast.literal_eval(node)


def config_data(path):
    values = {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("data", "model", "k_shot", "regis_train_list"):
                    values[target.id] = literal(node.value)
    return values


def manifest_summary(path):
    info = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return info
    info.update(bytes=path.stat().st_size, sha256=sha(path), mtime=iso(path))
    if path.stat().st_size > 4 * 1024 * 1024:
        info["note"] = "manifest exceeds 4MB; SHA only"
        return info
    try:
        value = json.load(open(str(path), encoding="utf-8"))
    except BaseException as exc:
        info["json_error"] = type(exc).__name__
        return info
    if not isinstance(value, dict):
        info["top_type"] = type(value).__name__
        return info
    info["top_keys"] = sorted(value)[:64]
    picked = {}
    for key in ("class_space", "space", "num_classes", "num_base", "num_novel",
                "calibration", "calibration_sha256", "calibration_path",
                "provenance", "source", "source_sha256", "anchors_sha256",
                "manifest_version", "version", "seed", "split"):
        if key not in value:
            continue
        item = value[key]
        if isinstance(item, (str, int, float, bool)) or item is None:
            picked[key] = item
        elif isinstance(item, dict):
            picked[key] = "dict:" + ",".join(sorted(item)[:16])
        elif isinstance(item, list):
            picked[key] = "list:%d" % len(item)
        else:
            picked[key] = type(item).__name__
    info["picked"] = picked
    detail = {}
    for key in ("schema", "split", "target_mode", "package_granularity", "scene_root",
                "calibration_json", "calibration_sha256", "parent_manifest", "scene_set_sha256",
                "total_points", "n_scenes", "conf_source", "label_provenance"):
        if key in value and (isinstance(value[key], (str, int, float, bool)) or value[key] is None):
            detail[key] = value[key]
    space = value.get("class_space")
    if isinstance(space, dict) and len(space) <= 32:
        trimmed = {}
        for name, item in space.items():
            if isinstance(item, (str, int, float, bool)) or item is None:
                trimmed[name] = item
            elif isinstance(item, (list, tuple)) and len(item) <= 64:
                trimmed[name] = list(item)
        detail["class_space"] = trimmed
    info["detail"] = detail
    return info


def anchor_info(entry):
    config = Path(entry["original_config_path"])
    info = {"config_path": str(config), "config_exists": config.is_file()}
    if not config.is_file():
        return info
    try:
        data = config_data(config).get("data", {})
        train = data.get("train", {}) if isinstance(data, dict) else {}
        info["dual_teacher_target_dir"] = train.get("dual_teacher_target_dir")
        info["dual_teacher_manifest"] = train.get("dual_teacher_manifest")
        info["dual_teacher_strict"] = train.get("dual_teacher_strict")
        info["num_bases"] = data.get("num_bases") if isinstance(data, dict) else None
        info["num_base_novels"] = data.get("num_base_novels") if isinstance(data, dict) else None
        names = data.get("names") if isinstance(data, dict) else None
        info["names"] = list(names) if isinstance(names, (list, tuple)) else None
    except BaseException as exc:
        info["parse_error"] = type(exc).__name__
        text = config.read_text(encoding="utf-8", errors="replace")
        for name in ("dual_teacher_target_dir", "dual_teacher_manifest"):
            match = re.search(name + r"\s*=\s*'([^']+)'", text)
            info[name] = match.group(1) if match else None
    target = info.get("dual_teacher_target_dir")
    if isinstance(target, str):
        folder = Path(target)
        info["target_dir_exists"] = folder.is_dir()
        if folder.is_dir():
            try:
                listing = sorted(os.listdir(str(folder)))
                info["target_dir_entries"] = len(listing)
                info["target_dir_sample"] = listing[:5]
            except BaseException as exc:
                info["target_dir_error"] = type(exc).__name__
    manifest = info.get("dual_teacher_manifest")
    info["manifest"] = manifest_summary(Path(manifest)) if isinstance(manifest, str) else None
    return info


ledger_path = LEDGER
ledger = json.load(open(str(ledger_path), encoding="utf-8"))
rows = {}
for key in sorted(ledger["entries"]):
    entry = ledger["entries"][key]
    if not key.startswith("scpp"):
        continue
    original = Path(entry["original_config_path"])
    log = original.parent / "train.log"
    row = {"dataset": entry["dataset"], "shot": entry["shot"], "regis": entry["regis"],
           "original_config_path": str(original), "log_path": str(log),
           "log_exists": log.is_file(), "expected_hm": EXPECTED.get(key)}
    if log.is_file():
        row["log"] = scan(log)
        row["log"].update(mtime=iso(log))
        final = row["log"].get("latest_hm_final") or {}
        actual = final.get("HM_IoU")
        row["hm_check"] = None if actual is None else {
            "logged_hm_fraction": actual, "logged_hm_percent": actual * 100,
            "rounded2": round(actual * 100, 2), "expected": EXPECTED.get(key),
            "abs_delta_rounded2": abs(round(actual * 100, 2) - EXPECTED[key]) if key in EXPECTED else None,
        }
    else:
        row["log"] = {"exists": False}
        row["hm_check"] = None
    row["anchor"] = anchor_info(entry)
    rows[key] = row

result = {
    "schema_version": 1,
    "attempt": "source_history_attempt1",
    "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": os.uname().nodename,
    "policy": "read-only; exactly original_config_path.parent/train.log; no backups; no torch/GPU; no remote writes",
    "ledger": {"path": str(ledger_path), "sha256": sha(ledger_path)},
    "expected_hm_source": "coordinator-provided historical HM (2 decimals)",
    "entries": rows,
}
present = [r for r in rows.values() if r["log_exists"]]
result["summary"] = {
    "entries": len(rows),
    "logs_present": len(present),
    "logs_missing": [k for k, r in rows.items() if not r["log_exists"]],
    "logs_with_eval_final": sum(1 for r in present if r["log"].get("latest_eval_final")),
    "logs_with_epoch80": sum(1 for r in present if r["log"]["counts"]["epoch80"]),
    "logs_with_saving_last": sum(1 for r in present if r["log"]["counts"]["saving_last"]),
    "logs_with_testing_on": sum(1 for r in present if r["log"]["counts"]["testing"]),
    "hm_rounded2_match": sum(1 for r in present
                             if r.get("hm_check") and r["hm_check"]["abs_delta_rounded2"] == 0),
}
print(json.dumps(result, ensure_ascii=False, indent=1))
'''


def main():
    last_error = None
    for attempt in range(1, 4):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "a800",
             "/usr/bin/python3.10 -I -B -"],
            input=REMOTE, text=True, encoding="utf-8", capture_output=True, timeout=1800)
        if result.returncode == 0:
            value = json.loads(result.stdout)
            if OUT.exists():
                print(json.dumps(value, ensure_ascii=False, indent=1))
                return 0
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with OUT.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=1, allow_nan=False)
                stream.write("\n")
            print(json.dumps(value["summary"], ensure_ascii=False))
            return 0
        last_error = result.stderr.strip() or ("rc=%d" % result.returncode)
        sys.stderr.write("attempt %d failed: %s\n" % (attempt, last_error[-500:]))
        time.sleep(5)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
