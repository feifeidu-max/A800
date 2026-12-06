"""Support-side selection criteria that are candidate-agnostic.

Every criterion here is computable on held-out physical parents using only
authorized support labels. They differ in *what they optimise*, not in the
candidate grid, so a comparison across criteria is budget-symmetric.
"""
import numpy as np

FLOOR = 1e-30


def _iou_terms(pred, truth, classes):
    conf = np.bincount(truth.astype(np.int64) * classes + pred.astype(np.int64),
                       minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(conf).astype(np.float64)
    union = conf.sum(0, dtype=np.float64) + conf.sum(1, dtype=np.float64) - tp
    return tp, union, conf


def macro_iou(pred, truth, classes, rows):
    tp, union, _ = _iou_terms(pred, truth, classes)
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    mask = np.zeros(classes, dtype=bool)
    mask[list(rows)] = True
    if not mask.any():
        return 0.0
    return float(iou[mask].mean())


def balanced_accuracy(pred, truth, classes, rows):
    _, _, conf = _iou_terms(pred, truth, classes)
    total = conf.sum(1).astype(np.float64)
    recall = np.divide(np.diag(conf).astype(np.float64), total,
                       out=np.zeros(classes, dtype=np.float64), where=total > 0)
    mask = np.zeros(classes, dtype=bool)
    mask[list(rows)] = True
    if not mask.any():
        return 0.0
    return float(recall[mask].mean())


def fold_balanced(criterion, pred, truth, groups, classes, rows, fold_ids):
    """Average the criterion over held-out parents, so large rooms cannot dominate."""
    values = []
    for fold in np.unique(fold_ids):
        keep = fold_ids == fold
        if np.count_nonzero(keep) < 2:
            continue
        values.append(criterion(pred[keep], truth[keep], classes, rows))
    return float(np.mean(values)) if values else 0.0
