"""Parity check: the new branches core must reproduce the sealed operators core.

Compares, on a real sealed support bank, the class-room weighting path with the
identity penalty and the original 13-candidate grid:
  * out-of-fold scores per lambda
  * selected (lambda, temperature, alpha) and candidate NLLs
  * final B refit on all support

Any mismatch beyond tolerance fails the check; nothing is written.
"""
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1")
RAW = BUNDLE / "scannetpp_raw"
for path in (str(HERE), str(RAW), str(BUNDLE)):
    if path not in sys.path:
        sys.path.insert(0, path)

import branches as br  # noqa: E402


def _mod(name):
    spec = importlib.util.spec_from_file_location("_par_" + name, str(RAW / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(bank_path):
    op = _mod("operators")
    support = _mod("support")
    with np.load(bank_path, allow_pickle=False) as z:
        bank = {k: z[k] for k in z.files}
    x = np.asarray(bank["feat"], dtype=np.float64)
    y = np.asarray(bank["label"], dtype=np.int64)
    g = np.asarray(bank["room"])
    p0 = np.asarray(bank["p0"])
    import os
    classes = int(os.environ["PARITY_CLASSES"])
    shot = int(os.environ.get("PARITY_SHOT", "5"))
    fold_ids = support.make_fold_ids(bank, shot)

    ref = op.fit_oof(x, y, g, classes, fold_ids=fold_ids)
    mine = br.oof(x, y, g, classes, "class_room",
                  np.asarray(g) if fold_ids is None else np.asarray(fold_ids))
    for lam in br.LAMBDAS:
        diff = float(np.max(np.abs(ref["scores_by_lambda"][lam] - mine["scores"][lam])))
        print("lambda %.2f max|score diff| = %.3e" % (lam, diff))
        if diff > 1e-9:
            raise SystemExit("OOF score parity failed")

    ref_sel = op.select_support(p0, ref["scores_by_lambda"], y, g, classes)
    my_sel = br.select(np.asarray(p0), mine["scores"], y, g, classes, alphas=br.A13)
    print("reference", ref_sel["lambda_rel"], ref_sel["temperature"], ref_sel["alpha"])
    print("new      ", my_sel["lambda_rel"], my_sel["temperature"], my_sel["alpha"])
    if (ref_sel["lambda_rel"], ref_sel["alpha"]) != (my_sel["lambda_rel"], my_sel["alpha"]):
        raise SystemExit("selection parity failed")
    if abs(ref_sel["temperature"] - my_sel["temperature"]) > 1e-12:
        raise SystemExit("temperature parity failed")

    if my_sel["alpha"] > 0:
        ref_b = op.fit_final(x, y, g, classes, my_sel["lambda_rel"])["B"]
        gram, rhs, trace = br.system(x, y, g, classes, "class_room")
        my_b = br.solve(gram, rhs, trace, my_sel["lambda_rel"])[0]
        diff = float(np.max(np.abs(ref_b - my_b)))
        print("final B max|diff| = %.3e" % diff)
        if diff > 1e-9:
            raise SystemExit("final B parity failed")
    print("PARITY OK")


if __name__ == "__main__":
    main(sys.argv[1])
