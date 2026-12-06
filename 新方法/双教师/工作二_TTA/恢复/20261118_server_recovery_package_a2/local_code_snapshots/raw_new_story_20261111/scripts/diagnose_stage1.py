"""Post-hoc read-only diagnostic over sealed stage-1 predictions.

Counts, per branch, how many valid points the branch changes relative to the
source prediction and whether those changes fix or break the point. Query GT is
already legitimately open at evaluation time; this script only re-reads it to
tabulate outcomes and never selects anything.

Not part of the sealed stage chain: it verifies the prediction and evaluation
seals, then writes a plain analysis record under analysis/.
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
    spec = importlib.util.spec_from_file_location("_dg_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    import hashlib
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        raise SystemExit("REFUSE existing: %s" % output)
    common = _mod("common", RAW)
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    report = {"note": "post-hoc counts over sealed predictions; no selection, GT already open",
              "runs": {}}
    for key in ("sc200_k5_r1", "scpp_k5_r1"):
        entry = ledger["entries"][key]
        classes = int(entry["num_classes"])
        fio = _mod("feature_io", BUNDLE / "joint_inference" if entry["dataset"] == "sc200" else RAW)
        label_name = "segment200.npy" if entry["dataset"] == "sc200" else "segment.npy"
        for seed in (20261106, 20261107):
            pred_dir = root / "runs" / ("%s_d12_evaluate2_s%d_a1" % (key, seed))
            metrics = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
            pred_seal = metrics["prediction_seal_sha256"]
            predict_dir = root / "runs" / ("%s_d12_predict2_s%d_a1" % (key, seed))
            seal = common.verify_seal(predict_dir, pred_seal)
            names = metrics["branches"]
            totals = {name: dict(changed=0, fixed=0, broken=0, net=0,
                                 source_correct=0, branch_correct=0)
                      for name in names}
            valid_total = 0
            for scene in metrics["gt_identity"]:
                rel = "predictions/" + scene + ".npz"
                with np.load(str(predict_dir / rel), allow_pickle=False) as z:
                    pred = np.asarray(z["pred"])
                gt_path = Path(entry["data_root"]) / "val" / scene / label_name
                labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()),
                                                     allow_pickle=False),
                                             range(classes), fio.RAW_CLASS_IDS)
                valid = labels >= 0
                valid_total += int(np.count_nonzero(valid))
                truth = labels[valid]
                source = pred[0][valid]
                source_ok = source == truth
                totals[names[0]]["source_correct"] += int(np.count_nonzero(source_ok))
                totals[names[0]]["branch_correct"] += int(np.count_nonzero(source_ok))
                for index in range(1, len(names)):
                    branch = pred[index][valid]
                    name = names[index]
                    branch_ok = branch == truth
                    changed = branch != source
                    fixed = (~source_ok) & branch_ok
                    broken = source_ok & (~branch_ok)
                    totals[name]["changed"] += int(np.count_nonzero(changed))
                    totals[name]["fixed"] += int(np.count_nonzero(fixed))
                    totals[name]["broken"] += int(np.count_nonzero(broken))
                    totals[name]["net"] += int(np.count_nonzero(fixed)) - int(np.count_nonzero(broken))
                    totals[name]["source_correct"] += int(np.count_nonzero(source_ok))
                    totals[name]["branch_correct"] += int(np.count_nonzero(branch_ok))
            report["runs"]["%s_s%d" % (key, seed)] = dict(
                dataset=entry["dataset"], valid_points=valid_total,
                prediction_seal_sha256=pred_seal, branches=totals)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(sha(output))
    for run, block in report["runs"].items():
        print("==", run, "valid", block["valid_points"])
        for name, row in block["branches"].items():
            print("%-18s changed=%9d fixed=%9d broken=%9d net=%9d corr=%9d" % (
                name, row["changed"], row["fixed"], row["broken"], row["net"],
                row["branch_correct"]))


if __name__ == "__main__":
    main()
