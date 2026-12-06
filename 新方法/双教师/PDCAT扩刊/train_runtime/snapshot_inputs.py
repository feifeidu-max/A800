"""Snapshot original four-setting configurations without executing them."""

import hashlib
import json
from pathlib import Path

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
LEDGER = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/plans_v1/source_ledger.json")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("existing immutable snapshot differs: " + str(path))
    else:
        with path.open("xb") as fp:
            fp.write(raw)


def main():
    source = json.loads(LEDGER.read_text(encoding="utf-8"))
    expected = {f"{d}_k{k}_r{r}" for d in ("sc200", "scpp") for k in (1, 5) for r in range(1, 6)}
    if set(source["entries"]) != expected:
        raise ValueError("source ledger does not cover exactly twenty settings")
    target = BASE / "repo/ext_train/original_configs"
    target.mkdir(parents=True, exist_ok=True)
    entries = {}
    for key in sorted(expected):
        row = source["entries"][key]
        original = Path(row["original_config_path"])
        original_sha = sha256(original)
        if original_sha != row["config_sha256"]:
            raise ValueError(key + ": original configuration changed")
        path = target / (key + ".py")
        save_once(path, original.read_bytes())
        entries[key] = {"path": str(path), "sha256": original_sha,
                        "source": str(original), "dataset": row["dataset"],
                        "shot": row["shot"], "regis": row["regis"],
                        "support_sha256": row["support_sha256"]}
    weights = {}
    for dataset in ("sc200", "scpp"):
        weights[dataset] = {}
        for name in ("model_best.pth", "gradient_basis.pth"):
            path = BASE / "assets" / ("phase1_" + dataset) / name
            weights[dataset][name] = {"path": str(path), "bytes": path.stat().st_size,
                                     "sha256": sha256(path)}
    report = {"schema": "pdcat_training_input_snapshots_v1", "complete": True,
              "source_ledger_sha256": sha256(LEDGER),
              "query_or_val_gt_used": False, "configuration_code_executed": False,
              "entries": entries, "initial_weights": weights}
    out = BASE / "p0/original_configs_manifest.json"
    save_once(out, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps({"complete": True, "configs": len(entries),
                      "manifest": str(out), "sha256": sha256(out)}))


if __name__ == "__main__":
    main()
