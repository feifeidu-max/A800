"""Independently check the local four-setting archive without project imports."""
import argparse
import hashlib
import json
from pathlib import Path


METRICS = ("base_iou", "novel_iou", "hm", "miou", "accuracy")
EXPECTED_SUMMARY = "8314371e0f47f5cd83512302083bfe3b701bbeff8a93beb503b00de3d4808c75"
EXPECTED_REPORT = "c60db0d4e548b6448a0e68e46af4709ad7d3c45a4c7c9b38551a383e48d4db0e"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(a, b):
    assert abs(a - b) <= 1e-10, (a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    work, out = Path(args.work), Path(args.out)
    assert not out.exists(), "Fresh output required"
    archive = work / "实验记录/20261109_raw_four_settings"
    summary_path = archive / "summary_four_settings_attempt1.json"
    report_path = archive / "report_four_settings_attempt1.md"
    assert digest(summary_path) == EXPECTED_SUMMARY
    assert digest(report_path) == EXPECTED_REPORT
    summary = read_json(summary_path)
    deployed = read_json(archive / "deploy_attempt1/inventory.json")
    manifest = deployed["manifest"]
    encoded = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    assert hashlib.sha256(encoded).hexdigest() == deployed["manifest_sha256"]
    code_checks = {}
    for relative, expected in manifest["code"].items():
        actual_path = work / relative
        if relative == "scannetpp_raw/runtime.py":
            actual_path = work / "feature_preprocess_registered/runtime.py"
        actual = digest(actual_path)
        code_checks[relative] = {"expected": expected, "actual": actual, "match": expected == actual}
        assert expected == actual, relative
    protocol = work / "双数据集一五样本raw验证_固定协议_20261109.md"
    assert digest(protocol) == manifest["protocol_sha256"]
    result = {
        "summary_sha256": digest(summary_path),
        "report_sha256": digest(report_path),
        "manifest_sha256": deployed["manifest_sha256"],
        "protocol_sha256": digest(protocol),
        "code_files_verified": len(code_checks),
        "code_checks": code_checks,
        "settings": {},
        "scope": "Local archive arithmetic and deployment identity only; no live prediction or GT read.",
    }
    for setting, block in summary["settings"].items():
        rows = block["rows"]
        assert set(rows) == {str(i) for i in range(1, 6)}
        if setting == "sc200_k5":
            assert block["aggregate"] is None
            assert all(r.get("reference") == "completed_in_20261108_five_registrations" for r in rows.values())
            result["settings"][setting] = {"scope": "Reference only; not populated in this JSON"}
            continue
        classes = 57 if setting.startswith("sc200") else 30
        per_registration = []
        all_seed_deltas = []
        for regis in range(1, 6):
            row = rows[str(regis)]
            assert row["status"] == "complete"
            assert len(row["per_seed"]) == 2
            for seed in row["per_seed"]:
                for branch in ("source", "raw"):
                    metric = seed[branch]
                    b, n = metric["base_iou"], metric["novel_iou"]
                    close(metric["hm"], 2 * b * n / (b + n))
                    close(metric["miou"], (12 * b + (classes - 12) * n) / classes)
                    assert all(0 <= metric[k] <= 100 for k in METRICS)
                all_seed_deltas.append(seed["raw"]["hm"] - seed["source"]["hm"])
            for branch in ("source", "raw"):
                for metric in METRICS:
                    close(row["metrics"][branch][metric], sum(s[branch][metric] for s in row["per_seed"]) / 2)
            for metric in METRICS:
                close(row["delta"][metric], row["metrics"]["raw"][metric] - row["metrics"]["source"][metric])
            per_registration.append({
                "registration": regis,
                "source": row["metrics"]["source"],
                "raw": row["metrics"]["raw"],
                "delta": row["delta"],
                "selection": row["selection"],
                "seed_delta_hm": [s["raw"]["hm"] - s["source"]["hm"] for s in row["per_seed"]],
            })
        aggregate = block["aggregate"]
        assert aggregate["registrations"] == 5
        for branch in ("source", "raw"):
            for metric in METRICS:
                close(aggregate[branch][metric], sum(r["metrics"][branch][metric] for r in rows.values()) / 5)
        for metric in METRICS:
            close(aggregate["delta"][metric], aggregate["raw"][metric] - aggregate["source"][metric])
        result["settings"][setting] = {
            "aggregate": aggregate,
            "positive_registrations": sum(r["delta"]["hm"] > 0 for r in rows.values()),
            "positive_seed_pairs": sum(d > 0 for d in all_seed_deltas),
            "seed_pair_delta_min": min(all_seed_deltas),
            "seed_pair_delta_max": max(all_seed_deltas),
            "per_registration": per_registration,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(out), "code_files_verified": len(code_checks),
                      "settings": {k: {q: v[q] for q in ("aggregate", "positive_registrations", "positive_seed_pairs", "seed_pair_delta_min", "seed_pair_delta_max") if q in v}
                                   for k, v in result["settings"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
