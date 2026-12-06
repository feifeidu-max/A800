"""Reuse the fixed E4 FP16 transport audit for aligned dual-teacher ScanNet++ support."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import types

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("Use Python -I -B")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "2"

import numpy as np

HOME = Path("/chencen005/users/duqifei")
STAGE = HOME / "hcis_fedfold_full_20261130_run01.k27jyP"
HERE = Path(__file__).resolve().parent
OUT = STAGE / "scpp_dual_fp16_transport_r1_20261130_run01.json"
FP16 = "dp_fp16_transport.py"
SUPPORT = "support_dual_scpp.py"
SHA = {FP16: "0b9b0b7e77a35425673c0f147141f90ff3a4fcb0457cd352338078c6fc7363d2",
       SUPPORT: "b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b"}
R1 = ("ec4a433fba54ae93902a449e9766bba2181d67be82685f404594b5b4644ed925",
      "scpp_dual_fit_aligned_r1_a1", "7a1bf1e2040afa19c711e46b38ace9e2fbed28000f0b3e5ad0b47539537a072e")
R1_SPECTRAL_SHA = "acea3ccc73a5b94b000d192243272eec3ca571ff29e002eb15119508d2ae178e"
HEX = re.compile("[0-9a-f]{64}")
FITDIR = re.compile("scpp_dual_fit_aligned_[A-Za-z0-9_]{1,48}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_code(name):
    supplied = globals().get("STREAM_INPUTS")
    path = HERE / name
    data = path.read_bytes() if supplied is None else supplied[name]
    require(sha(data) == SHA[name], "unexpected support or FP16 implementation")
    mod = types.ModuleType("_scpp_fp16_" + path.stem)
    mod.__file__ = str(path)
    if supplied is not None:
        mod.STREAM_INPUTS = supplied
    exec(compile(data, str(path), "exec"), mod.__dict__)
    return mod


def selector(args):
    bindings = {1: R1}
    for reg, support_sha, aligned_dir, aligned_sha in args:
        require(reg in ("2", "3", "4", "5") and int(reg) not in bindings and HEX.fullmatch(support_sha)
                and HEX.fullmatch(aligned_sha) and FITDIR.fullmatch(aligned_dir), "invalid or duplicate --bind")
        bindings[int(reg)] = support_sha, aligned_dir, aligned_sha
    return bindings


def install_audit(readable, output):
    protected = (Path("/datasets"), Path("/chencen005/server_management/datasets"),
                 HOME / "work2_recovery_20261118_v1/repo", HOME / "open3dis_cache")
    write = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        require(p.suffix not in (".pth", ".ckpt") and not any(p.is_relative_to(d) for d in protected),
                "dataset and checkpoint reads are forbidden")
        if p.is_relative_to(STAGE):
            require(p == output or (p in readable and not args[2] & write), "non-support stage artifact or write refused")

    sys.addaudithook(audit)


def evaluate(fp16, spectral, dp, loader, reg, p, a, binding):
    support_sha, _, aligned_sha = binding
    key = f"scpp_k5_r{reg}"
    seal_path, ref_path = a / "aligned_seal.json", a / "e4_spectral.json"
    seal = fp16.pinned_json(seal_path, aligned_sha)
    ref = seal["evidence"]["spectral"]
    require(seal["schema"] == "hcis_fedfold_dual_scpp_aligned_seal_v1" and seal["status"] == "complete"
            and seal["query_accessed"] is False and seal["support_only"] is True and seal["no_gpu"] is True
            and seal["scope"]["scope"] == f"dualteacher_{key}" and seal["parent_support_sha256"] == support_sha
            and ref["path"] == str(ref_path) and HEX.fullmatch(ref["sha256"]), "aligned seal identity differs")
    require(reg != 1 or ref["sha256"] == R1_SPECTRAL_SHA, "r1 spectral report digest changed")
    for name, expected in ((SUPPORT, SHA[SUPPORT]), ("dp_spectral_damping.py", fp16.SPECTRAL_SHA),
                           ("dp_readout.py", spectral.CORE_HASH)):
        require(seal["code_sha256"][name] == expected, "aligned code contract differs")
    old = fp16.pinned_json(ref_path, ref["sha256"])
    require(old["schema"] == "hcis_fedfold_e4_spectral_support_v1" and old["status"] == "complete"
            and old["query_accessed"] is False and old["d12_scores_accessed"] is False
            and old["fixed_seed_diagnostics_not_a_DP_release"] is True
            and old["clip_norm"] == dp.CLIP and old["kappa"] == spectral.KAPPA
            and old["heldout_metrics_contract"]["fixed_softmax_temperature"] == spectral.TEMPERATURE
            and old["privacy"]["noise_plan"]["seed"] == dp.NOISE_SEED, "spectrum protocol differs")
    bank, who, previous = loader.load_e2_support(p, support_sha)
    require(previous is None and who == old["input"] and who["registration"] == reg and who["role"] == "train_support"
            and who["seal_sha256"] == support_sha and old["classes"] == 30 and old["features"] == 256,
            "bank differs from the aligned spectral input")
    x, y, rooms, ids = (bank[k] for k in ("features", "labels", "rooms", "row_ids"))
    physical_rooms = len(np.unique(rooms))
    require(x.shape == (old["support_rows"], 256) and (len(y), physical_rooms) == loader.PINS[reg][-2:],
            "registered support shape differs")
    result = fp16.run_scope(spectral, dp, (x, y, rooms, ids, who, 30), old)
    return {**result, "key": key, "physical_rooms": physical_rooms, "aligned_seal_sha256": aligned_sha,
            "spectral_report_sha256": ref["sha256"], "spectral_report_path": str(ref_path)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--registrations", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    cli.add_argument("--bind", action="append", nargs=4, default=[],
                     metavar=("REG", "SUPPORT_SHA", "ALIGNED_DIR", "ALIGNED_SHA"), help="bind a verified r2-r5 scope")
    cli.add_argument("--out", type=Path, default=OUT, help="new scpp_dual_fp16_transport_*.json in the stage")
    args = cli.parse_args()
    bindings, out = selector(args.bind), args.out
    require(len(set(args.registrations)) == len(args.registrations) and STAGE.resolve(strict=True) == STAGE
            and out.parent == STAGE and out.suffix == ".json" and out.stem.startswith("scpp_dual_fp16_transport_")
            and not out.exists() and not out.is_symlink(), "use a fresh valid output and unique registrations")
    fp16, loader = load_code(FP16), load_code(SUPPORT)
    spectral = fp16.spectral_module()
    dp = spectral.module("dp_readout", spectral.CORE_HASH)
    require(dp.CLIP == 4 and dp.EPS == (0.5, 1, 2, 5, 10) and dp.REPS == 16 and dp.DELTA == 1e-5
            and spectral.KAPPA == spectral.TEMPERATURE == 1, "original E4 protocol changed")
    skipped, runnable, readable = [], [], set()
    for reg in sorted(args.registrations):
        key = f"scpp_k5_r{reg}"
        root = STAGE / (key + "_dual_support") / "result"
        if not (root / "bank.npz").is_file():
            skipped.append({"key": key, "reason": "missing_bank_no_wait"})
        elif reg not in bindings:
            skipped.append({"key": key, "reason": "missing_verified_binding_no_wait"})
        else:
            binding = bindings[reg]
            aligned = STAGE / binding[1] / key
            sources = {root / n for n in (*loader.MEMBERS, "seal.json")} | {aligned / n for n in ("aligned_seal.json", "e4_spectral.json")}
            if not all(path.is_file() for path in sources):
                skipped.append({"key": key, "reason": "incomplete_support_or_spectral_seal_no_wait"})
            else:
                readable.update(sources)
                runnable.append((reg, root, aligned, binding))
    install_audit(readable, out)
    start = perf_counter()
    rows = [evaluate(fp16, spectral, dp, loader, *task) for task in runnable]
    result = {"schema": "hcis_fedfold_e4_center_postprocess_fp16_dual_scpp_v1",
              "status": "complete" if rows else "no_completed_scope", "scope_count": len(rows), "rows": rows,
              "skipped": skipped, "codec_selftest": fp16.rounding_selftest(),
              "script_sha256": globals().get("SCRIPT_SHA256") or sha(Path(__file__).read_bytes()),
              "code_sha256": {**SHA, "dp_spectral_damping.py": fp16.SPECTRAL_SHA, "dp_readout.py": spectral.CORE_HASH},
              "protocol": "Same fixed central Gaussian draw encoded as FP64 or FP16. Decode to FP64 before unchanged PSD, "
                          "ridge, W and fixed-temperature scoring on held-out support. No clipping of FP16 codes or retry. "
                          "Same-draw encoding is DP post-processing in the ideal center mechanism, not private site upload. "
                          "Fixed seeds, the no-noise control and this internal report are not DP releases.",
              "aggregate": fp16.aggregate(dp, rows) if rows else None, "no_gpu": True, "query_or_d12_accessed": False,
              "INT8": False, "prior_15_scopes_rerun": False, "seconds": perf_counter() - start}
    print(json.dumps({"evidence": str(out), "sha256": spectral.publish(out, result), "completed": len(rows),
                      "skipped": skipped}), flush=True)


if __name__ == "__main__":
    main()
