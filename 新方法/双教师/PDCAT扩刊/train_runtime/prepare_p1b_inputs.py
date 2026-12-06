"""Prepare and audit the fixed C/B training-domain holdout pilot, without GPU work."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
SCRIPTS = BASE / "repo/ext_train"
PYTHON = BASE / "env_pointcept/bin/python"
SNAPSHOT = BASE / "source_snapshots/p1b_holdout_r1"
ADAPTER = BASE / "budget_assets/full_20261125T110940Z/adapter.json"
STATE = BASE / "logs/p1b_preparation_state.json"
RECEIPT = BASE / "p0/p1b_inputs_ready.json"
sys.path.insert(0, str(SCRIPTS))
from run_reserved import digest, UTC8, write_state


def cpu(script, arguments, label):
    log = BASE / "logs" / (label + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with log.open("x", encoding="utf-8") as out:
        result = subprocess.run([str(PYTHON), "-I", "-B", str(script)] + [str(a) for a in arguments],
                                cwd=str(BASE / "repo"), env=env, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError("CPU stage failed: " + label + "; see " + str(log))
    print(label + " passed", flush=True)
    return {"label": label, "log": str(log), "log_sha256": digest(log)}


def audit(case):
    key, variant = case
    dataset = key.split("_")[0]
    holdout = BASE / "p0" / ("holdout_" + dataset + "_r2.json")
    stem = "p1b_holdout_r1_" + key + "_" + variant
    config = SCRIPTS / "configs" / (stem + ".py")
    bank = ADAPTER.parent / "derived_banks" / key
    cpu(SCRIPTS / "prepare_experiment_config.py", ["--adapter", ADAPTER,
        "--registration", key, "--variant", variant, "--bank", bank,
        "--instance-dir", BASE / "instance_evidence" / key,
        "--pilot-epochs", "8", "--holdout-manifest", holdout,
        "--run-name", "p1b_holdout_r1", "--output", config], "config_" + stem)
    gate = BASE / "p0" / (stem + "_input_gate.json")
    cpu(SCRIPTS / "check_training_inputs.py", ["--config", config, "--output", gate], "audit_" + stem)
    return {"registration": key, "variant": variant, "config": str(config),
            "protocol": str(config.with_suffix(".protocol.json")), "input_gate": str(gate)}


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or STATE.exists() or RECEIPT.exists():
        raise ValueError("CPU preparation requires a fresh state and no visible GPU")
    state = {"schema": "pdcat_paired_preparation_state_v1", "status": "cpu_stage_running",
             "stage": "p1b_runtime_tests", "pid": os.getpid(), "ready_cases": [],
             "completed_cpu_stages": [], "training_started": False, "full_experiment_complete": False,
             "updated_utc8": datetime.now(UTC8).isoformat()}
    write_state(STATE, state)
    try:
        tests = []
        for name in ("test_pdcat_trainer.py", "test_run_reserved.py", "test_strict_datasets.py",
                     "test_prepare_experiment_config.py", "test_holdout_split.py", "test_training_holdout_metrics.py"):
            tests.append(cpu(SNAPSHOT / name, [], "p1b_" + Path(name).stem))
            state["completed_cpu_stages"].append(name)
            write_state(STATE, state)
        for dataset in ("sc200", "scpp"):
            cpu(SCRIPTS / "holdout_split.py", ["--adapter", ADAPTER, "--dataset", dataset,
                "--fold", "2", "--output", BASE / "p0" / ("holdout_" + dataset + "_r2.json")],
                "p1b_split_" + dataset)
        state.update(stage="p1b_configs_and_input_audits", updated_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
        keys = ("sc200_k1_r2", "sc200_k5_r2", "scpp_k1_r2", "scpp_k5_r2")
        runs = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(audit, (key, variant)) for key in keys for variant in ("C", "B")]
            for future in as_completed(futures):
                run = future.result()
                runs.append(run)
                state["completed_cpu_stages"].append(run["registration"] + "_" + run["variant"])
                state["ready_cases"] = [key for key in keys if sum(r["registration"] == key for r in runs) == 2]
                write_state(STATE, state)
        result = {"schema": "pdcat_p1b_input_preparation_v1", "complete": True,
                  "query_or_val_gt_used": False, "runs": sorted(runs, key=lambda r: (r["registration"], r["variant"])),
                  "tests": tests, "trainer_sha256": digest(SCRIPTS / "pdcat_trainer.py"),
                  "reader_sha256": digest(BASE / "repo/pointcept/datasets/strict_datasets.py"),
                  "holdout_metrics_sha256": digest(SCRIPTS / "training_holdout_metrics.py")}
        with RECEIPT.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        state.update(status="p1b_inputs_ready", finished_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
    except BaseException as exc:
        state.update(status="preparation_failed", error=type(exc).__name__ + ": " + str(exc),
                     finished_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
        raise


if __name__ == "__main__":
    main()
