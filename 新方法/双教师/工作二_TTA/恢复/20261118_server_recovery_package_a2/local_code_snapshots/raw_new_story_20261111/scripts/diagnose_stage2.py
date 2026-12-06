"""Stage-2 post-hoc diagnostic: does the per-point gate add anything over a constant shrink?

Compares the gate against the support-estimated constant-alpha control point by
point on GT. Post-hoc analysis of already-sealed predictions; selects nothing.
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

BUNDLE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/bundle_v1")
RAW = BUNDLE / "scannetpp_raw"
LEDGER = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/plans_v1/source_ledger.json")


def _mod(name, base):
    spec = importlib.util.spec_from_file_location("_dg2_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        raise SystemExit("REFUSE existing: %s" % output)
    common = _mod("common", RAW)
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    report = {"note": "gate vs constant-alpha control, point-wise on GT; post-hoc, selects nothing"}
    for key in ("sc200_k5_r1", "scpp_k5_r1"):
        entry = ledger["entries"][key]
        classes = int(entry["num_classes"])
        fio = _mod("feature_io", BUNDLE / "joint_inference" if entry["dataset"] == "sc200" else RAW)
        label_name = "segment200.npy" if entry["dataset"] == "sc200" else "segment.npy"
        for seed in (20261106, 20261107):
            ev = root / "runs" / ("%s_d12_evaluate3_s%d_a1" % (key, seed))
            metrics = json.loads((ev / "metrics.json").read_text(encoding="utf-8"))
            pred_dir = root / "runs" / ("%s_d12_predict3_s%d_a1" % (key, seed))
            seal = common.verify_seal(pred_dir, metrics["prediction_seal_sha256"])
            names = metrics["branches"]
            index = {name: i for i, name in enumerate(names)}
            acc = {}
            for mode in ("parent", "point", "pseudo"):
                for right_name in ("const", "raw22"):
                    acc["gate_vs_%s|%s" % (right_name, mode)] = dict(
                        differ=0, first_right=0, second_right=0, both_right=0, both_wrong=0)
            for scene in metrics["gt_identity"]:
                with np.load(str(pred_dir / "predictions" / (scene + ".npz")), allow_pickle=False) as z:
                    pred = np.asarray(z["pred"])
                gt_path = Path(entry["data_root"]) / "val" / scene / label_name
                labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()),
                                                     allow_pickle=False),
                                             range(classes), fio.RAW_CLASS_IDS)
                valid = labels >= 0
                truth = labels[valid]
                for mode in ("parent", "point", "pseudo"):
                    left = pred[index["gate_" + mode]][valid]
                    for right_name in ("const", "raw22"):
                        key_name = right_name if right_name == "raw22" else "%s_%s" % (right_name, mode)
                        right = pred[index[key_name]][valid]
                        row = acc["gate_vs_%s|%s" % (right_name, mode)]
                        ok_l = left == truth
                        ok_r = right == truth
                        row["differ"] += int(np.count_nonzero(left != right))
                        row["first_right"] += int(np.count_nonzero((left != right) & ok_l & (~ok_r)))
                        row["second_right"] += int(np.count_nonzero((left != right) & ok_r & (~ok_l)))
                        row["both_right"] += int(np.count_nonzero(ok_l & ok_r))
                        row["both_wrong"] += int(np.count_nonzero((~ok_l) & (~ok_r)))
            if "gate_parent" in index and "gate_point" in index:
                pass
            report["%s_s%d" % (key, seed)] = acc
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    for run, block in report.items():
        if not isinstance(block, dict) or "note" in block:
            continue
        print("==", run)
        for name, row in sorted(block.items()):
            if name.endswith("|parent") and "vs_const" in name or "vs_raw22" in name and name.endswith("|parent"):
                print("  %-24s differ=%9d gate_right=%8d control_right=%8d" % (
                    name, row["differ"], row["first_right"], row["second_right"]))


if __name__ == "__main__":
    main()
