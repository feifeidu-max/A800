"""Finish CPU assets as teacher caches arrive, then run limited model probes."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path("/chencen005/users/duqifei/pdcat_ext_train_v1")
REPO = BASE / "repo"
SCRIPTS = REPO / "ext_train"
PYTHON = BASE / "env_pointcept/bin/python"
ADAPTER = BASE / "budget_assets/full_20261125T110940Z/adapter.json"
STATE = BASE / "logs/paired_preparation_r2_state.json"
KEYS = ("sc200_k1_r2", "sc200_k5_r2", "scpp_k1_r2", "scpp_k5_r2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_reserved import clock, digest, validate_queue, write_state, UTC8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def live_stage(script, key):
    text = subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "args="], text=True)
    return any(str(SCRIPTS / script) in line and ("--registration " + key) in line
               for line in text.splitlines())


def before_deadline():
    if (clock("2026-11-28 00:00") - datetime.now(UTC8)).total_seconds() < 900:
        raise RuntimeError("reserved time is insufficient for a new stage")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wait_manifest(path, state):
    last = None
    while not path.is_file():
        before_deadline()
        state.update(status="waiting_for_teacher", waiting_for=str(path), updated_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
        teacher_state = read(BASE / "logs/teacher_queue_r1_state.json")
        if teacher_state.get("status") in {"stage_failed", "interrupted", "lease_finished", "reservation_no_longer_usable"}:
            raise RuntimeError("upstream teacher queue stopped: " + str(teacher_state))
        if last != str(path):
            print(json.dumps({"waiting_for": str(path)}), flush=True)
            last = str(path)
        time.sleep(30)
    value = read(path)
    require(value.get("complete") is True, "upstream manifest is not complete: " + str(path))
    return value


def cpu(script, arguments, name, state):
    before_deadline()
    log = BASE / "logs" / (name + ".log")
    require(not log.exists(), "existing stage log requires reconciliation: " + str(log))
    state.update(status="cpu_stage_running", stage=name, log=str(log), updated_utc8=datetime.now(UTC8).isoformat())
    write_state(STATE, state)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PDCAT_CLIP_CACHE=str(BASE / "assets/clip"))
    command = [str(PYTHON), "-I", str(SCRIPTS / script)] + [str(a) for a in arguments]
    with log.open("x", encoding="utf-8") as out:
        result = subprocess.run(command, cwd=str(REPO), env=env, stdout=out, stderr=subprocess.STDOUT)
    require(result.returncode == 0, "stage failed, return code %d; see %s" % (result.returncode, log))
    state["completed_cpu_stages"].append(name)
    write_state(STATE, state)


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "asset controller itself must be CPU-only")
    require(not STATE.exists(), "an existing preparation controller needs reconciliation")
    state = {"schema": "pdcat_paired_preparation_state_v1", "status": "starting",
             "completed_cpu_stages": [], "ready_cases": [], "training_started": False,
             "full_experiment_complete": False, "pid": os.getpid()}
    with STATE.open("x", encoding="utf-8") as fp:
        json.dump(state, fp)
    try:
        stages = []
        for key in KEYS:
            teacher = BASE / "teacher_evidence/full_r1" / key
            wait_manifest(teacher / "manifest.json", state)
            bank = ADAPTER.parent / "derived_banks" / key
            bank_manifest = bank / "manifest.json"
            while bank.exists() and not bank_manifest.exists() and live_stage("build_strict_bank.py", key):
                state.update(status="waiting_for_existing_bank", waiting_for=str(bank_manifest))
                write_state(STATE, state)
                before_deadline()
                time.sleep(20)
            if not bank_manifest.is_file():
                require(not bank.exists(), "incomplete bank has no live producer; inspect before retrying")
                cpu("build_strict_bank.py", ["--adapter", ADAPTER, "--registration", key,
                    "--teacher-dir", teacher, "--instance-dir", BASE / "instance_evidence" / key],
                    "bank_r2_" + key, state)
            require(read(bank_manifest).get("complete") is True, "bank is incomplete")
            reliability = BASE / "reliability/r2" / key / "reliability.json"
            if not reliability.is_file():
                receipt = wait_manifest(BASE / "p0/reliability_fitter_v2_checks.json", state)
                require(receipt.get("passed") is True and receipt.get("query_or_val_gt_used") is False
                        and digest(SCRIPTS / "fit_training_reliability.py") == receipt.get("source_sha256"),
                        "fitter correction has not passed tests for this exact source")
                prior_key = key.split("_")[0] + "_k1_r2"
                prior = BASE / "teacher_evidence/full_r1" / prior_key
                wait_manifest(prior / "manifest.json", state)
                cpu("fit_training_reliability.py", ["--adapter", ADAPTER,
                    "--prior-teacher-dir", prior, "--teacher-dir", teacher,
                    "--instance-dir", BASE / "instance_evidence" / key,
                    "--registration", key, "--out-dir", reliability.parent],
                    "reliability_r2_" + key, state)
            require(read(reliability).get("complete") is True, "reliability model is incomplete")
            for variant in ("C", "AB"):
                config = SCRIPTS / "configs" / ("pilot_r2_" + key + "_" + variant + ".py")
                if not config.exists():
                    arguments = ["--adapter", ADAPTER, "--registration", key,
                        "--variant", variant, "--bank", bank,
                        "--instance-dir", BASE / "instance_evidence" / key,
                        "--pilot-epochs", "8", "--run-name", "r2", "--output", config]
                    if variant == "AB":
                        arguments += ["--reliability-json", reliability]
                    cpu("prepare_experiment_config.py", arguments, "config_r2_" + key + "_" + variant, state)
                gate = BASE / "p0" / (config.stem + "_input_gate.json")
                if not gate.is_file():
                    cpu("check_training_inputs.py", ["--config", config, "--output", gate],
                        "inputs_r2_" + key + "_" + variant, state)
                proof = read(gate)
                require(proof.get("scope") == "training_input_probe" and proof.get("full_p0_pass") is False,
                        "input checks cannot be promoted to completed model P0")
                script = SCRIPTS / "run_model_training.py"
                stages.append({"id": "model_probe_r2_" + key + "_" + variant,
                    "kind": "training", "command": [str(PYTHON), "-I", str(script),
                        "--config", str(config), "--protocol", str(config.with_suffix(".protocol.json")),
                        "--gate", str(gate), "--probe-updates", "1"],
                    "script_sha256": digest(script),
                    "gates": [{"path": str(gate), "sha256": digest(gate)}]})
            state["ready_cases"].append(key)
            write_state(STATE, state)
        queue = {"schema": "pdcat_reserved_queue_v1", "reservation_id": 12, "gpu": 2,
                 "start_utc8": "2026-11-26 00:00", "end_utc8": "2026-11-28 00:00",
                 "ready": True, "scope": "eight one-update GPU input probes, not benchmark training",
                 "stages": stages}
        validate_queue(queue)
        queue_path = BASE / "p0/model_probe_queue_r2.json"
        with queue_path.open("x", encoding="utf-8") as fp:
            json.dump(queue, fp, indent=2)
            fp.write("\n")
        state.update(status="waiting_for_teacher_gpu_release", queue=str(queue_path))
        write_state(STATE, state)
        while True:
            before_deadline()
            upstream = read(BASE / "logs/teacher_queue_r1_state.json")
            require(upstream["status"] not in {"stage_failed", "interrupted", "lease_finished"},
                    "teacher queue failed before handoff")
            if upstream["status"] == "preparation_completed":
                require(len(upstream["completed_stages"]) == 8, "teacher queue did not finish every setting")
                break
            time.sleep(20)
        state.update(status="gpu_model_probes_running", training_started=True)
        write_state(STATE, state)
        model_state = BASE / "logs/model_probe_queue_r2_state.json"
        result = subprocess.run([str(PYTHON), "-I", str(SCRIPTS / "run_reserved.py"),
            "--queue", str(queue_path), "--state", str(model_state)], cwd=str(REPO))
        require(result.returncode == 0 and read(model_state).get("status") == "completed",
                "GPU model probes did not all pass; inspect the exact failing log")
        state.update(status="model_input_probes_completed", finished_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
        print(json.dumps(state), flush=True)
    except BaseException as exc:
        state.update(status="preparation_failed", error=type(exc).__name__ + ": " + str(exc),
                     finished_utc8=datetime.now(UTC8).isoformat())
        write_state(STATE, state)
        raise


if __name__ == "__main__":
    main()
