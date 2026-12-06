#!/usr/bin/env python3
"""CPU-only evaluation entry for the fresh HOP3D readout experiments.

Query ground truth is opened only here, after both complete query seals and
every prediction member have been verified.  The adapter is shared with the
stage runner so seal identities stay identical.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3")
BUNDLE = ROOT / "bundle_v1"
TOOLS = ROOT / "tools_v1"


def _load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prediction-dir-a", required=True)
    p.add_argument("--prediction-seal-a", required=True)
    p.add_argument("--prediction-dir-b", required=True)
    p.add_argument("--prediction-seal-b", required=True)
    p.add_argument("--tools-dir", default=str(TOOLS))
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    runner = _load(HERE / "hop3d_readout_run.py", "_hop3d_run_entry")
    common_module = _load(BUNDLE / "scannetpp_raw" / "common.py", "_hop3d_common")
    evaluate = _load(BUNDLE / "scannetpp_raw" / "evaluate.py", "_hop3d_evaluate")
    adapter = runner.Hop3DCommon(common_module, runner.sha(Path(HERE / "hop3d_readout_run.py")),
                                 args.tools_dir)
    evaluate.evaluate(args, adapter)
    print(json.dumps({"status": "complete", "stage": "evaluate", "key": args.key,
                      "out": args.out_dir,
                      "seal_sha256": runner.sha(Path(args.out_dir) / "seal.json")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
