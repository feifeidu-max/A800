#!/usr/bin/env python3
"""N7 finite post-hoc failure description from saved artifacts only.

No fitting, inference, GT/label-file access, gate changes, or metric re-evaluation.
BA/NA/HA and corrections are copied from summary.json; confusion summaries use
saved CM/pairchanges. This is NOT the independent saved-result audit.
Prints JSON to stdout and writes no experiment output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

BRANCHES = ("source", "source_only", "native_only", "main", "shuffled")
VOCAB_SHA = "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite saved fold statistic")
    return dict(minimum=float(values.min()), q25=float(np.quantile(values, .25)),
                median=float(np.median(values)), q75=float(np.quantile(values, .75)),
                maximum=float(values.max()), mean=float(values.mean()))


def named_pair_counts(left, right, names, top=6):
    if len(left) == 0:
        return []
    matrix = np.bincount(left * len(names) + right, minlength=len(names) ** 2).reshape(len(names), len(names))
    return top_cells(matrix, names, top)


def top_cells(matrix, names, top=6, exclude_diagonal=False):
    pairs = [(int(matrix[i, j]), int(i), int(j)) for i, j in zip(*np.nonzero(matrix)) if not exclude_diagonal or i != j]
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [dict(count=n, from_class=i, from_label=names[i], to_class=j, to_label=names[j]) for n, i, j in pairs[:top]]


def confusion_groups(cm, base=12):
    # Counts, not class/room-balanced accuracies. The axes are the saved GT class
    # and prediction class; no raw GT vector is read or re-evaluated.
    return dict(total=int(cm.sum()), base_correct=int(np.trace(cm[:base, :base])),
                novel_correct=int(np.trace(cm[base:, base:])),
                base_to_wrong_base=int(cm[:base, :base].sum() - np.trace(cm[:base, :base])),
                base_to_novel=int(cm[:base, base:].sum()), novel_to_base=int(cm[base:, :base].sum()),
                novel_to_wrong_novel=int(cm[base:, base:].sum() - np.trace(cm[base:, base:])))


def summarize(root, vocabulary):
    root = Path(root)
    summary_path = root / "summary.json"
    summary = read_json(summary_path)
    if summary.get("status") != "completed" or summary.get("decision") != "stop":
        raise ValueError("this finite diagnostic expects the completed fixed stop result")
    if sha(vocabulary) != VOCAB_SHA:
        raise ValueError("frozen vocabulary identity mismatch")
    names = read_json(vocabulary)["ordered_labels"]
    folds = [read_json(path) for path in sorted((root / "folds").glob("fold_*.json"))]
    if len(folds) != 191 or len(names) != 57:
        raise ValueError("unexpected saved fold/class inventory")
    fold_info = {}
    for branch in ("source_only", "main", "shuffled"):
        fits = [row["fits"][branch] for row in folds]
        weights = np.array([row["held_rows"] for row in folds])
        b = np.array([fit["b"] for fit in fits])
        zero = b == 0.0  # exact bound; no invented near-zero threshold
        fold_info[branch] = dict(converged_folds=sum(fit["converged"] for fit in fits),
            a=describe([fit["a"] for fit in fits]), b=describe(b),
            b_over_a=describe([fit["b"] / fit["a"] for fit in fits]),
            b_exact_zero_folds=int(zero.sum()), b_exact_zero_fold_percent=float(100 * zero.mean()),
            held_rows_under_zero_b=int(weights[zero].sum()),
            sigma=None if branch == "source_only" else describe([fit["sigma"] for fit in fits]),
            objective=describe([fit["objective"] for fit in fits]),
            iterations=describe([fit["iterations"] for fit in fits]),
            max_saved_projected_gradient=float(max(fit["projected_gradient_inf"] for fit in fits)))
    objective_delta = describe([row["fits"]["source_only"]["objective"] - row["fits"]["main"]["objective"] for row in folds])
    with np.load(root / "evaluation.npz", allow_pickle=False) as data:
        cm, changes = data["cm"], data["pairchanges"]
    with np.load(root / "oof_predictions.npz", allow_pickle=False) as data:
        branch_names, pred = data["branch_names"].tolist(), data["predictions"]
    if branch_names != list(BRANCHES) or cm.shape != (5, 57, 57) or changes.shape != pred.shape or pred.shape != (5, 7135):
        raise ValueError("saved artifact axes mismatch")
    native_fixes = changes[2] == 1
    main_fixes, main_damage, main_wrong = changes[3] == 1, changes[3] == -1, changes[3] == 2
    branch_data = {}
    for index, branch in enumerate(BRANCHES):
        row = summary["results"][branch]
        branch_data[branch] = dict(saved_metrics={key: row[key] for key in ("B_A", "N_A", "H_A", "micro_accuracy")},
            saved_changes={key: row["changes"][key] for key in ("corrected", "damaged", "net_corrected", "wrong_to_wrong")},
            confusion_counts=confusion_groups(cm[index]),
            top_gt_to_wrong_prediction=top_cells(cm[index], names, exclude_diagonal=True))
    class_changes = summary["results"]["main"]["changes"]
    class_net = np.asarray(class_changes["class_corrected"]) - np.asarray(class_changes["class_damaged"])
    rooms = class_changes["per_room"]
    main_transitions = dict(
        corrected_prediction_changes=named_pair_counts(pred[0, main_fixes], pred[3, main_fixes], names),
        damaged_prediction_changes=named_pair_counts(pred[0, main_damage], pred[3, main_damage], names),
        wrong_to_wrong_prediction_changes=named_pair_counts(pred[0, main_wrong], pred[3, main_wrong], names))
    overlap = dict(source_native_disagreements=int(np.count_nonzero(pred[0] != pred[2])),
        main_source_changed_points=int(np.count_nonzero(pred[0] != pred[3])),
        shuffled_source_changed_points=int(np.count_nonzero(pred[0] != pred[4])),
        native_correct_on_source_error_saved=int(native_fixes.sum()),
        main_correct_among_native_fixes=int(np.count_nonzero(native_fixes & main_fixes)),
        main_fixes_without_native_argmax_correct=int(np.count_nonzero(main_fixes & ~native_fixes)),
        main_damages_with_native_already_wrong=int(np.count_nonzero(main_damage & (changes[2] == -1))),
        note="Post-hoc overlap only; no oracle selector/predictions/gate and no deployable benefit is claimed")
    net_by_class = [dict(class_id=i, label=names[i], corrected=class_changes["class_corrected"][i],
                         damaged=class_changes["class_damaged"][i], net=int(class_net[i])) for i in range(57) if class_net[i] != 0]
    return dict(scope="finite saved-artifact description; not independent audit or metric re-evaluation",
        inputs={"summary_sha256":sha(summary_path), "evaluation_sha256":sha(root / "evaluation.npz"),
                "prediction_sha256":sha(root / "oof_predictions.npz"), "vocabulary_sha256":VOCAB_SHA},
        saved_decision=summary["decision"], saved_gates=summary["performance_gates"],
        saved_comparison=summary["comparison"], fold_coefficients=fold_info,
        source_minus_main_training_objective=objective_delta,
        objective_note="weighted training CE plus fixed regularizer; not held-out loss or causal evidence",
        branches=branch_data, posthoc_overlap=overlap, main_changes=main_transitions,
        main_class_net=net_by_class,
        main_room_net=dict(positive=sum(v["net_corrected"] > 0 for v in rooms.values()),
                           negative=sum(v["net_corrected"] < 0 for v in rooms.values()),
                           zero=sum(v["net_corrected"] == 0 for v in rooms.values())),
        limitations=summary["limitations"], raw_label_arrays_read=False, saved_GT_derived_counts_used=True,
        scores_refitted=False, new_forward=False, gate_changed=False, independent_audit_performed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", required=True)
    parser.add_argument("--vocabulary", required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.fit_dir, args.vocabulary), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
