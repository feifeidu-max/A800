#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path("/duqifei/duqifei/fewshot")
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PYTHON = "/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR = Path(os.environ.get("ROUTE57_LOG_DIR", ROOT / "logs" / "route57_prospective_short_candidates"))
TAG = os.environ.get("ROUTE57_TAG", "route57_prospective_short_p1_20260604_run1")
EPOCHS = int(os.environ.get("ROUTE57_EPOCHS", "5"))
NUM_WORKER = int(os.environ.get("ROUTE57_NUM_WORKER", "0"))
TASKS_PER_GPU = int(os.environ.get("ROUTE57_TASKS_PER_GPU", "1"))
PID_DIR = LOG_DIR / f"pids_{TAG}"

GPU_ACTIVE_TIMEOUT_SECONDS = 900
GPU_ACTIVE_MEMORY_MB = 1024
GPU_ACTIVE_UTIL_PERCENT = 5
ACTIVE_CONFIRMATIONS = 2
ALLOWED_GPUS = {
    int(item.strip())
    for item in os.environ.get("ROUTE_ALLOWED_GPUS", "6,7").split(",")
    if item.strip()
}

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "CUDA error: out of memory",
    "out of memory",
)

FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


@dataclass(frozen=True)
class CandidateTask:
    candidate_id: str
    blind_pool_id: str
    blind_candidate_id: str
    dataset: str
    split: str
    family: str
    candidate: str
    train_config_name: str
    public_parameters: str
    reference_name: str
    reference_config: str
    reference_weight: str
    seed: int
    gpu: int

    @property
    def exp_name(self) -> str:
        return f"{self.dataset}_k1_{self.candidate}_{self.split}_{TAG}_{self.candidate_id}_ep{EPOCHS}_bs12"

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def backbone_weight(self) -> str:
        return f"/duqifei/duqifei/fewshot/exp/{self.dataset}/ptv3_bk/model/model_best.pth"

    @property
    def checkpoint(self) -> Path:
        state_path = self.exp_dir / "supervisor_state.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        checkpoint = payload.get("final_checkpoint")
        if checkpoint and Path(checkpoint).is_file():
            return Path(checkpoint)
        attempts = payload.get("attempts") or []
        if attempts:
            attempt_dir = attempts[-1].get("attempt_dir")
            if attempt_dir:
                path = Path(attempt_dir) / "model" / f"{self.split}_model_last.pth"
                if path.is_file():
                    return path
        matches = sorted((REPO / "exp" / self.dataset).glob(f"{self.exp_name}_attempt*"))
        if matches:
            path = matches[-1] / "model" / f"{self.split}_model_last.pth"
            if path.is_file():
                return path
        return self.exp_dir / "model" / f"{self.split}_model_last.pth"

    @property
    def config_path(self) -> Path:
        state_path = self.exp_dir / "supervisor_state.json"
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        attempts = payload.get("attempts") or []
        if attempts:
            config_file = attempts[-1].get("config_file")
            if config_file:
                path = REPO / config_file
                if path.is_file():
                    return path
            attempt_dir = attempts[-1].get("attempt_dir")
            if attempt_dir:
                path = Path(attempt_dir) / "config.py"
                if path.is_file():
                    return path
        return self.exp_dir / "config.py"

    def log_candidates(self) -> list[Path]:
        paths = [self.exp_dir / "train.log", self.exp_dir / "test.log", self.exp_dir / "supervisor.log"]
        for attempt in sorted((REPO / "exp" / self.dataset).glob(f"{self.exp_name}_attempt*")):
            paths.extend([attempt / "train.log", attempt / "test.log", attempt / "supervisor_train.out"])
        return paths


def ref_paths(dataset: str, split: str) -> tuple[str, str]:
    base = (
        f"exp/{dataset}/{dataset}_k1_upr_ai095_nbmix_fgtight_{split}_"
        "route21_p4_ai095_fgtight_full5_gpu67_20260530_run1_bs12"
    )
    return f"{base}/config.py", f"{base}/model/{split}_model_last.pth"


def build_tasks() -> list[CandidateTask]:
    specs = [
        ("scannet200", "regis2", 4),
        ("scannet200", "regis5", 5),
        ("scannetpp", "regis2", 6),
        ("scannetpp", "regis5", 7),
    ]
    override = os.environ.get("ROUTE57_GPU_ASSIGNMENTS", "").strip()
    if override:
        gpu_by_pool: dict[str, int] = {}
        for item in override.split(","):
            key, value = item.rsplit(":", 1)
            gpu_by_pool[key.strip()] = int(value.strip())
        specs = [
            (dataset, split, gpu_by_pool.get(f"{dataset}:{split}", gpu))
            for dataset, split, gpu in specs
        ]
    for dataset, split, gpu in specs:
        if gpu not in ALLOWED_GPUS:
            raise ValueError(
                f"pool {dataset}:{split} maps to forbidden GPU {gpu}; "
                f"allowed={sorted(ALLOWED_GPUS)}"
            )
    rows: list[CandidateTask] = []
    seed_base = 57004000
    for pool_idx, (dataset, split, gpu) in enumerate(specs, start=1):
        ref_config, ref_weight = ref_paths(dataset, split)
        if dataset == "scannetpp":
            sbal_candidate = "upr_ai095_sbal_fgtight_expand1375_bgcap2"
            sbal_config = "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand1375_bgcap2"
        else:
            sbal_candidate = "upr_ai095_sbal_fgtight_expand125_bgcap2"
            sbal_config = "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_expand125_bgcap2"
        families = [
            (
                "novel_expansion_background_cap",
                "upr_ai095_nbmix_fgtight_expand125_bgcap2",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
                "expansion=1.25;background_cap=2;sampling=novel_base_mix",
            ),
            (
                "support_balanced_lowtail_probe",
                sbal_candidate,
                sbal_config,
                "support_balanced=true;background_cap=2",
            ),
            (
                "background_cap_only_conservative_probe",
                "upr_ai095_nbmix_fgtight_bgcap1",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_bgcap1",
                "background_cap=1;expansion=none;sampling=novel_base_mix",
            ),
        ]
        for cand_idx, (family, candidate, train_config_name, public_parameters) in enumerate(families, start=1):
            rows.append(
                CandidateTask(
                    candidate_id=f"{dataset}_{split}_p{pool_idx:02d}_c{cand_idx:02d}",
                    blind_pool_id=f"prospective_pool_{pool_idx:02d}",
                    blind_candidate_id=f"prospective_candidate_{pool_idx:02d}{chr(64 + cand_idx)}",
                    dataset=dataset,
                    split=split,
                    family=family,
                    candidate=candidate,
                    train_config_name=train_config_name,
                    public_parameters=public_parameters,
                    reference_name="upr_ai095_nbmix_fgtight",
                    reference_config=ref_config,
                    reference_weight=ref_weight,
                    seed=seed_base + pool_idx * 100 + cand_idx,
                    gpu=gpu,
                )
            )
    selected = {
        item.strip()
        for item in os.environ.get("ROUTE57_CANDIDATE_IDS", "").split(",")
        if item.strip()
    }
    if selected:
        rows = [row for row in rows if row.candidate_id in selected]
        if not rows:
            raise ValueError(f"ROUTE57_CANDIDATE_IDS selected no tasks: {sorted(selected)}")
    return rows


TASKS = build_tasks()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (LOG_DIR / f"supervisor_{TAG}.out").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=20).stdout.strip()
    except Exception:
        return ""


def read_tail(path: Path, limit: int = 800000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def final_metric(path: Path) -> tuple[float, float, float, float] | None:
    matches = FINAL_RE.findall(read_tail(path))
    if not matches:
        return None
    return tuple(float(value) for value in matches[-1])


def has_oom(paths: list[Path]) -> tuple[bool, Path | None, str]:
    for path in paths:
        text = read_tail(path).lower()
        for pattern in OOM_PATTERNS:
            if pattern.lower() in text:
                return True, path, pattern
    return False, None, ""


def gpu_rows(gpu_ids: set[int]) -> dict[int, dict[str, int]]:
    out = run(
        [
            "nvidia-smi",
            f"--id={','.join(str(gpu) for gpu in sorted(gpu_ids))}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: dict[int, dict[str, int]] = {}
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows[int(parts[0])] = {"memory_used_mb": int(parts[1]), "utilization_gpu": int(parts[2])}
        except ValueError:
            pass
    return rows


def active_gpus(gpu_ids: set[int]) -> set[int]:
    active = set()
    for gpu, row in gpu_rows(gpu_ids).items():
        if row["memory_used_mb"] > GPU_ACTIVE_MEMORY_MB or row["utilization_gpu"] >= GPU_ACTIVE_UTIL_PERCENT:
            active.add(gpu)
    return active


def spawn(cmd: list[str], out_path: Path, env: dict[str, str]) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    log(f"spawn: {' '.join(cmd)} > {out_path}")
    run_env = os.environ.copy()
    run_env.update(env)
    return subprocess.Popen(
        cmd,
        cwd=REPO,
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=run_env,
        start_new_session=True,
    )


def close_proc(proc: subprocess.Popen) -> None:
    try:
        if proc.stdout:
            proc.stdout.close()
    except Exception:
        pass


def kill_all(procs: dict[CandidateTask, subprocess.Popen]) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
    time.sleep(5)
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass


def train_cmd(task: CandidateTask) -> list[str]:
    return [
        PYTHON,
        "scripts/auto_resume_train.py",
        "--dataset",
        task.dataset,
        "--config",
        task.train_config_name,
        "--exp-name",
        task.exp_name,
        "--gpu",
        str(task.gpu),
        "--num-gpus",
        "1",
        "--python",
        PYTHON,
        "--bs-list",
        "12",
        "--regis",
        task.split,
        "--option",
        f"regis_train_list=[{task.split}]",
        "--option",
        f"backbone_weight={task.backbone_weight}",
        "--option",
        f"epoch={EPOCHS}",
        "--option",
        f"eval_epoch={EPOCHS}",
        "--option",
        "batch_size=12",
        "--option",
        "batch_size_val=1",
        "--option",
        "batch_size_test=1",
        "--option",
        f"num_worker={NUM_WORKER}",
        "--option",
        f"seed={task.seed}",
        "--poll-seconds",
        "30",
        "--max-attempts",
        "1",
        "--no-auto-speedup-on-idle",
        "--no-epoch-rebatch",
        "--rcpl-chunk-list",
        "32768",
    ]


def monitor(procs: dict[CandidateTask, subprocess.Popen], out_paths: dict[CandidateTask, Path]) -> int:
    required = {task.gpu for task in procs}
    confirmations = 0
    deadline = time.monotonic() + GPU_ACTIVE_TIMEOUT_SECONDS
    while True:
        paths: list[Path] = []
        for task, out_path in out_paths.items():
            paths.append(out_path)
            paths.extend(task.log_candidates())
        found, path, pattern = has_oom(paths)
        if found:
            log(f"OOM detected path={path} pattern={pattern}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 90

        failed = [(task, proc.poll()) for task, proc in procs.items() if proc.poll() not in (None, 0)]
        if failed:
            for task, rc in failed:
                log(f"train failed task={task.candidate_id} rc={rc}")
            kill_all(procs)
            for proc in procs.values():
                close_proc(proc)
            return 1

        running = [task for task, proc in procs.items() if proc.poll() is None]
        if not running:
            for proc in procs.values():
                close_proc(proc)
            return 0

        rows = gpu_rows(required)
        active = active_gpus(required)
        if confirmations < ACTIVE_CONFIRMATIONS:
            if required.issubset(active):
                confirmations += 1
                (LOG_DIR / f"gpu_load_seen_{TAG}.status").write_text("1\n", encoding="utf-8")
                log(f"train gpu-active-confirmation {confirmations}/{ACTIVE_CONFIRMATIONS} rows={rows}")
                time.sleep(15)
                continue
            if time.monotonic() >= deadline:
                log(f"no real GPU load observed required={sorted(required)} active={sorted(active)} rows={rows}")
                kill_all(procs)
                for proc in procs.values():
                    close_proc(proc)
                return 91
            log(f"waiting-for-gpu-load running={len(running)} rows={rows}")
            time.sleep(30)
            continue

        log(f"train running={len(running)} rows={rows}")
        time.sleep(60)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_manifest() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tasks_payload = [asdict(task) for task in TASKS]
    payload = {
        "tag": TAG,
        "method": "LiBRA-3D Route57 fully prospective short candidate generation",
        "prospective_scope": (
            "Candidate families are instantiated after the frozen evidence contract. "
            "This stage trains short candidate checkpoints only; final audit metrics are not "
            "read or used for locked screening."
        ),
        "epochs": EPOCHS,
        "num_worker": NUM_WORKER,
        "batch_size": 12,
        "gpu_ids": sorted({task.gpu for task in TASKS}),
        "log_dir": str(LOG_DIR),
        "forbidden_inputs": [
            "query labels",
            "test labels",
            "validation labels",
            "dataset id for routing",
            "split id for routing",
            "final HM",
            "final IoU",
            "audit metric feedback",
        ],
        "candidate_families": sorted({task.family for task in TASKS}),
        "tasks": tasks_payload,
    }
    (LOG_DIR / f"manifest_{TAG}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    public_rows = []
    for task in TASKS:
        public_rows.append(
            {
                "tag": TAG,
                "blind_pool_id": task.blind_pool_id,
                "blind_candidate_id": task.blind_candidate_id,
                "family": task.family,
                "candidate": task.candidate,
                "public_parameters": task.public_parameters,
                "reference_name": task.reference_name,
                "gpu_id": task.gpu,
                "batch_size": 12,
                "epochs": EPOCHS,
                "num_worker": NUM_WORKER,
                "decision_stage": "pre_screening_candidate_generation",
                "forbidden_inputs_excluded": ";".join(payload["forbidden_inputs"]),
            }
        )
    write_csv(LOG_DIR / f"public_candidate_manifest_{TAG}.csv", public_rows)


def write_diag_manifest() -> Path:
    diag_tag = TAG.replace("short", "diag")
    diag_log_dir = LOG_DIR.parent / "route57_prospective_diag"
    tasks_payload = []
    missing = []
    for task in TASKS:
        if not task.checkpoint.is_file() or not task.config_path.is_file():
            missing.append(f"{task.candidate_id}: checkpoint={task.checkpoint} config={task.config_path}")
        tasks_payload.append(
            {
                "candidate_id": task.candidate_id,
                "blind_pool_id": task.blind_pool_id,
                "blind_candidate_id": task.blind_candidate_id,
                "dataset": task.dataset,
                "split": task.split,
                "family": task.family,
                "candidate": task.candidate,
                "reference_name": task.reference_name,
                "reference_config": task.reference_config,
                "reference_weight": task.reference_weight,
                "candidate_config": str(task.config_path.relative_to(REPO)),
                "candidate_weight": str(task.checkpoint.relative_to(REPO)),
                "train_config_name": task.train_config_name,
                "init_checkpoint": str(task.checkpoint),
                "seed": task.seed,
                "gpu": task.gpu,
            }
        )
    if missing:
        (LOG_DIR / f"missing_diag_inputs_{TAG}.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
        raise FileNotFoundError("missing diagnostic inputs; see missing_diag_inputs file")
    payload = {
        "tag": diag_tag,
        "method": "LiBRA-3D Route57 fully prospective diagnostic screening",
        "log_dir": str(diag_log_dir),
        "source_candidate_generation_tag": TAG,
        "candidate_pool_protocol": (
            "New short candidate checkpoints generated after the frozen evidence contract; "
            "locked screening must be written before any audit HM/IoU is read."
        ),
        "forbidden_inputs": ["HM", "IoU", "query labels", "test labels", "dataset id", "split id"],
        "gpu_ids": sorted({task.gpu for task in TASKS}),
        "batch_size": 12,
        "tasks": tasks_payload,
    }
    out = LOG_DIR / f"diag_manifest_{diag_tag}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def summarize() -> int:
    rows = []
    for task in TASKS:
        metric = None
        for path in [task.exp_dir / "train.log", *task.log_candidates()]:
            metric = final_metric(path)
            if metric is not None:
                break
        status = "ok" if task.checkpoint.is_file() and task.config_path.is_file() else "missing_checkpoint_or_config"
        rows.append(
            {
                "tag": TAG,
                "candidate_id": task.candidate_id,
                "blind_pool_id": task.blind_pool_id,
                "blind_candidate_id": task.blind_candidate_id,
                "dataset": task.dataset,
                "split": task.split,
                "family": task.family,
                "candidate": task.candidate,
                "epochs": EPOCHS,
                "gpu_id": task.gpu,
                "seed": task.seed,
                "checkpoint": str(task.checkpoint),
                "config_path": str(task.config_path),
                "train_metric_present_but_not_used_for_screening": bool(metric),
                "status": status,
            }
        )
    write_csv(LOG_DIR / f"results_{TAG}.csv", rows)
    diag_manifest = write_diag_manifest()
    lines = [
        f"Route57 prospective short candidate generation {TAG}",
        f"tasks={len(TASKS)} epochs={EPOCHS} num_worker={NUM_WORKER} gpu_ids={sorted({task.gpu for task in TASKS})}",
        "Final HM/IoU is not read for locked screening; diagnostics use candidate-reference logits.",
        f"diag_manifest={diag_manifest}",
    ]
    for row in rows:
        lines.append(
            "{candidate_id} {dataset} {split} {family} status={status} checkpoint={checkpoint}".format(**row)
        )
    (LOG_DIR / f"summary_{TAG}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(row["status"] == "ok" for row in rows) else 3


def run_train() -> int:
    if TASKS_PER_GPU <= 0:
        raise ValueError("ROUTE57_TASKS_PER_GPU must be positive")
    queues: dict[int, list[CandidateTask]] = {gpu: [] for gpu in sorted({task.gpu for task in TASKS})}
    for task in TASKS:
        if task.gpu not in ALLOWED_GPUS:
            raise ValueError(f"task {task.candidate_id} uses forbidden GPU {task.gpu}")
        queues[task.gpu].append(task)
    wave = 0
    while any(queues.values()):
        wave += 1
        wave_tasks = []
        for gpu in sorted(queues):
            for _ in range(TASKS_PER_GPU):
                if not queues[gpu]:
                    break
                wave_tasks.append(queues[gpu].pop(0))
        procs: dict[CandidateTask, subprocess.Popen] = {}
        outs: dict[CandidateTask, Path] = {}
        log(f"start train wave={wave} tasks={','.join(task.candidate_id for task in wave_tasks)}")
        for task in wave_tasks:
            if task.checkpoint.is_file() and task.config_path.is_file():
                log(f"skip completed task={task.candidate_id}")
                continue
            out = LOG_DIR / f"{task.candidate_id}_{TAG}.train.out"
            procs[task] = spawn(
                train_cmd(task),
                out,
                env={"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": str(task.gpu), "PYTHONUNBUFFERED": "1"},
            )
            (PID_DIR / f"{task.candidate_id}.pid").write_text(str(procs[task].pid), encoding="utf-8")
            outs[task] = out
        if procs:
            rc = monitor(procs, outs)
            if rc:
                return rc
    return 0


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    (PID_DIR / "supervisor.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    write_manifest()
    log(f"start tag={TAG} epochs={EPOCHS} num_worker={NUM_WORKER} batch_size=12 tasks={len(TASKS)}")
    rc = run_train()
    if rc != 0:
        (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
        return rc
    try:
        rc = summarize()
    except Exception as exc:
        log(f"summarize failed: {exc}")
        rc = 4
    (LOG_DIR / f"done_{TAG}.status").write_text(str(rc), encoding="utf-8")
    log(f"finish rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
