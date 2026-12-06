#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(os.environ.get("LIBRA3D_ROOT", "/duqifei/duqifei/fewshot"))
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
PYTHON = os.environ.get("LIBRA3D_PYTHON", "/duqifei/duqifei/.conda/envs/pointcept/bin/python")
LOG_DIR = Path(os.environ.get("LIBRA3D_LOG_DIR", ROOT / "logs" / "libra3d_gwptv3_formal_regis1"))
RESULT_DIR = Path(os.environ.get("LIBRA3D_RESULT_DIR", ROOT / "results" / "gw_ptv3_libra_compare_20260627" / "libra_formal_regis1"))
TAG = os.environ.get("LIBRA3D_TAG", "libra3d_gwptv3_formal_regis1_20260628_run1")

SHORT_EPOCH = 5
FULL_EPOCH = 20
BATCH_SIZE = 12
RCPL_CHUNK = 32768
K_FRONTIER = 1
ALLOWED_GPUS = (4, 5, 6, 7)
FORMAL_SHOT = int(os.environ.get("LIBRA3D_FORMAL_SHOT", "5"))
FORMAL_DATASET = os.environ.get("LIBRA3D_FORMAL_DATASET", "scannet200")
FORMAL_SPLIT = os.environ.get("LIBRA3D_FORMAL_SPLIT", "regis1")
FORMAL_POOL = os.environ.get("LIBRA3D_FORMAL_POOL", f"k{FORMAL_SHOT}_{FORMAL_DATASET}_{FORMAL_SPLIT}")
FORMAL_EXCLUDED_CANDIDATES = {"rcpl_v3u_static_partial_soft_retain"}

GATE = {
    "qcore": 1,
    "delta_mass_min": -0.10,
    "delta_mass_max": 0.0,
    "delta_ent_min": -0.20,
    "delta_ent_max": 0.0,
    "delta_margin_min": 0.0,
    "rb2n_max": 0.08,
    "rhbf_max": 0.05,
}
NOVEL_CONTRACTION_VETO = os.environ.get("LIBRA3D_NOVEL_CONTRACTION_VETO", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
NOVEL_CONTRACTION_THRESHOLD = float(os.environ.get("LIBRA3D_NOVEL_CONTRACTION_THRESHOLD", "-0.05"))
FORBIDDEN_INPUTS = [
    "validation labels",
    "query/test labels",
    "final HM",
    "final IoU",
    "dataset id",
    "split id",
]
FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
)


@dataclass(frozen=True)
class CandidateSpec:
    pool_id: str
    candidate_id: str
    shot: int
    dataset: str
    split: str
    family: str
    candidate_name: str
    config: str
    qcore: int
    seed: int
    unavailable_reason: str = ""

    @property
    def is_available(self) -> bool:
        return not self.unavailable_reason


@dataclass(frozen=True)
class ReferenceSpec:
    pool_id: str
    shot: int
    dataset: str
    split: str
    reference_name: str
    config: str
    seed: int


@dataclass(frozen=True)
class RunSpec:
    run_key: str
    pool_id: str
    shot: int
    dataset: str
    split: str
    role: str
    family: str
    action_name: str
    config: str
    seed: int
    epoch: int
    stage: str
    resume_from: str = ""
    qcore: int = 1

    @property
    def exp_name(self) -> str:
        return (
            f"{self.dataset}_k{self.shot}_{self.action_name}_{self.split}_"
            f"{TAG}_{self.run_key}_ep{self.epoch}_bs12"
        )

    @property
    def exp_dir(self) -> Path:
        return REPO / "exp" / self.dataset / self.exp_name

    @property
    def state_path(self) -> Path:
        return self.exp_dir / "supervisor_state.json"

    @property
    def backbone_weight(self) -> str:
        return f"{ROOT}/exp/{self.dataset}/ptv3_bk/model/model_best.pth"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def sanitize(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def read_tail(path: Path, limit: int = 1_000_000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def command_text(cmd: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(part) for part in cmd)


def command_text_with_env(cmd: list[str], gpu: int) -> str:
    return f"CUDA_VISIBLE_DEVICES={gpu} {command_text(cmd)}"


def process_alive(pid: object) -> bool:
    try:
        value = int(str(pid))
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    return subprocess.run(
        ["ps", "-p", str(value)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def config_exists(dataset: str, config: str) -> bool:
    return (REPO / "configs" / dataset / f"{config}.py").is_file()


def pool_id(shot: int, dataset: str, split: str) -> str:
    return f"k{shot}_{dataset}_{split}"


def candidate_seed(shot: int, dataset: str, split_idx: int, cand_idx: int) -> int:
    ds_code = 200 if dataset == "scannet200" else 310
    return 59000000 + shot * 100000 + ds_code * 100 + split_idx * 10 + cand_idx


def reference_seed(shot: int, dataset: str, split_idx: int) -> int:
    ds_code = 200 if dataset == "scannet200" else 310
    return 58500000 + shot * 100000 + ds_code * 100 + split_idx


def reference_config(shot: int) -> str:
    return f"semseg-pt-v3m1-0-gfsregistrain_k{shot}"


def split_index(split: str) -> int:
    match = re.fullmatch(r"regis([1-5])", split)
    if not match:
        raise ValueError(f"unsupported split: {split}")
    return int(match.group(1))


def candidate_templates(shot: int, dataset: str) -> list[tuple[str, str, str, int]]:
    if shot == 1:
        sbal_expand = "expand125" if dataset == "scannet200" else "expand1375"
        return [
            (
                "expansion_cap",
                "upr_ai095_nbmix_fgtight_expand125_bgcap2",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap2",
                1,
            ),
            (
                "expansion_cap",
                "upr_ai095_nbmix_fgtight_expand125_bgcap1",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_expand125_bgcap1",
                1,
            ),
            (
                "classwise_calibration",
                "upr_ps055_aioff",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ps055_aioff",
                1,
            ),
            (
                "classwise_calibration",
                "upr_ps065_ai095",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ps065_ai095",
                1,
            ),
            (
                "support_balanced_lowtail",
                f"upr_ai095_sbal_fgtight_{sbal_expand}_bgcap2",
                f"semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_sbal_fgtight_{sbal_expand}_bgcap2",
                1,
            ),
            (
                "background_cap_only",
                "upr_ai095_nbmix_fgtight_bgcap1",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight_bgcap1",
                1,
            ),
            (
                "reference_form",
                "upr_ai095_nbmix_fgtight",
                "semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight",
                1,
            ),
        ]
    templates = [
        (
            "expansion_cap",
            "nbmix_fgtight",
            "semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_fgtight",
            1,
        ),
        (
            "classwise_calibration",
            "ps055_aioff",
            "semseg-pt-v3m1-0-gfsregistrain_k5_ps055_aioff",
            1,
        ),
        (
            "classwise_calibration",
            "ps055_ai095",
            "semseg-pt-v3m1-0-gfsregistrain_k5_ps055_ai095",
            1,
        ),
        (
            "support_balanced_lowtail",
            "nbmix_support_balanced",
            "semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_support_balanced",
            1,
        ),
        (
            "background_cap_only",
            "nbmix_fgtight_halo_bgcap2",
            "semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_fgtight_halo_bgcap2",
            1,
        ),
        (
            "reference_form",
            "rcpl_v3u_static_partial_soft_retain",
            "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain",
            1,
        ),
    ]
    return [item for item in templates if item[1] not in FORMAL_EXCLUDED_CANDIDATES]


def build_references() -> list[ReferenceSpec]:
    return [
        ReferenceSpec(
            pool_id=FORMAL_POOL,
            shot=FORMAL_SHOT,
            dataset=FORMAL_DATASET,
            split=FORMAL_SPLIT,
            reference_name=f"baseline_original_k{FORMAL_SHOT}",
            config=reference_config(FORMAL_SHOT),
            seed=reference_seed(FORMAL_SHOT, FORMAL_DATASET, split_index(FORMAL_SPLIT)),
        )
    ]


def build_candidates() -> list[CandidateSpec]:
    specs: list[CandidateSpec] = []
    templates = candidate_templates(FORMAL_SHOT, FORMAL_DATASET)
    for cand_idx, (family, name, cfg, qcore) in enumerate(templates, start=1):
        unavailable = "" if config_exists(FORMAL_DATASET, cfg) else "config_missing"
        specs.append(
            CandidateSpec(
                pool_id=FORMAL_POOL,
                candidate_id=f"{FORMAL_POOL}_c{cand_idx:02d}",
                shot=FORMAL_SHOT,
                dataset=FORMAL_DATASET,
                split=FORMAL_SPLIT,
                family=family,
                candidate_name=name,
                config=cfg,
                qcore=qcore,
                seed=candidate_seed(FORMAL_SHOT, FORMAL_DATASET, split_index(FORMAL_SPLIT), cand_idx),
                unavailable_reason=unavailable,
            )
        )
    return specs


def candidate_pool_hash(rows: list[CandidateSpec]) -> str:
    payload = [
        {
            "candidate_id": r.candidate_id,
            "family": r.family,
            "candidate_name": r.candidate_name,
            "config": r.config,
            "qcore": r.qcore,
            "available": r.is_available,
        }
        for r in sorted(rows, key=lambda item: item.candidate_id)
    ]
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def reference_by_pool() -> dict[str, ReferenceSpec]:
    return {ref.pool_id: ref for ref in build_references()}


def candidates_by_pool(available_only: bool = True) -> dict[str, list[CandidateSpec]]:
    out: dict[str, list[CandidateSpec]] = {}
    for spec in build_candidates():
        if available_only and not spec.is_available:
            continue
        out.setdefault(spec.pool_id, []).append(spec)
    for group in out.values():
        group.sort(key=lambda item: item.candidate_id)
    return out


def run_key_for_candidate(spec: CandidateSpec, stage: str) -> str:
    return f"{spec.pool_id}_{spec.candidate_id.rsplit('_', 1)[-1]}_{stage}"


def run_key_for_reference(spec: ReferenceSpec, stage: str) -> str:
    return f"{spec.pool_id}_ref_{stage}"


def short_candidate_run(spec: CandidateSpec) -> RunSpec:
    return RunSpec(
        run_key=run_key_for_candidate(spec, "short5"),
        pool_id=spec.pool_id,
        shot=spec.shot,
        dataset=spec.dataset,
        split=spec.split,
        role="candidate",
        family=spec.family,
        action_name=spec.candidate_name,
        config=spec.config,
        seed=spec.seed,
        epoch=SHORT_EPOCH,
        stage="short5",
        qcore=spec.qcore,
    )


def short_reference_run(spec: ReferenceSpec) -> RunSpec:
    return RunSpec(
        run_key=run_key_for_reference(spec, "short5"),
        pool_id=spec.pool_id,
        shot=spec.shot,
        dataset=spec.dataset,
        split=spec.split,
        role="reference",
        family="reference",
        action_name=spec.reference_name,
        config=spec.config,
        seed=spec.seed,
        epoch=SHORT_EPOCH,
        stage="short5",
    )


def full_reference_run(spec: ReferenceSpec) -> RunSpec:
    return RunSpec(
        run_key=run_key_for_reference(spec, "full20"),
        pool_id=spec.pool_id,
        shot=spec.shot,
        dataset=spec.dataset,
        split=spec.split,
        role="reference",
        family="reference",
        action_name=spec.reference_name,
        config=spec.config,
        seed=spec.seed,
        epoch=FULL_EPOCH,
        stage="full20_reference",
    )


def full_candidate_run(spec: CandidateSpec, resume_from: str = "") -> RunSpec:
    return RunSpec(
        run_key=run_key_for_candidate(spec, "full20"),
        pool_id=spec.pool_id,
        shot=spec.shot,
        dataset=spec.dataset,
        split=spec.split,
        role="candidate",
        family=spec.family,
        action_name=spec.candidate_name,
        config=spec.config,
        seed=spec.seed,
        epoch=FULL_EPOCH,
        stage="full20_candidate",
        resume_from=resume_from,
        qcore=spec.qcore,
    )


def checkpoint_path(run: RunSpec) -> Path:
    payload = read_json(run.state_path)
    checkpoint = payload.get("final_checkpoint")
    if checkpoint and Path(checkpoint).is_file():
        return Path(checkpoint)
    attempts = payload.get("attempts") or []
    if attempts:
        attempt_dir = attempts[-1].get("attempt_dir")
        if attempt_dir:
            ckpt = Path(attempt_dir) / "model" / f"{run.split}_model_last.pth"
            if ckpt.is_file():
                return ckpt
    matches = sorted((REPO / "exp" / run.dataset).glob(f"{run.exp_name}_attempt*"))
    if matches:
        ckpt = matches[-1] / "model" / f"{run.split}_model_last.pth"
        if ckpt.is_file():
            return ckpt
    return run.exp_dir / "model" / f"{run.split}_model_last.pth"


def config_path(run: RunSpec) -> Path:
    payload = read_json(run.state_path)
    attempts = payload.get("attempts") or []
    if attempts:
        cfg = attempts[-1].get("config_file")
        if cfg and (REPO / cfg).is_file():
            return REPO / cfg
        attempt_dir = attempts[-1].get("attempt_dir")
        if attempt_dir and (Path(attempt_dir) / "config.py").is_file():
            return Path(attempt_dir) / "config.py"
    return run.exp_dir / "config.py"


def train_command(run: RunSpec) -> list[str]:
    cmd = [
        PYTHON,
        "scripts/auto_resume_train.py",
        "--dataset",
        run.dataset,
        "--config",
        run.config,
        "--exp-name",
        run.exp_name,
        "--gpu",
        "{gpu}",
        "--num-gpus",
        "1",
        "--python",
        PYTHON,
        "--bs-list",
        str(BATCH_SIZE),
        "--regis",
        run.split,
    ]
    if run.resume_from:
        cmd.extend(["--resume-from", run.resume_from])
    cmd.extend(
        [
            "--option",
            f"regis_train_list=[{run.split}]",
            "--option",
            f"backbone_weight={run.backbone_weight}",
            "--option",
            f"epoch={run.epoch}",
            "--option",
            f"eval_epoch={run.epoch}",
            "--option",
            f"batch_size={BATCH_SIZE}",
            "--option",
            "batch_size_val=1",
            "--option",
            "batch_size_test=1",
            "--option",
            "num_worker=0",
            "--option",
            f"seed={run.seed}",
            "--poll-seconds",
            "30",
            "--max-attempts",
            "1",
            "--no-auto-speedup-on-idle",
            "--no-epoch-rebatch",
            "--rcpl-chunk-list",
            str(RCPL_CHUNK),
        ]
    )
    return cmd


def train_finished(run: RunSpec) -> bool:
    return normalized_train_status(run) == "success" and checkpoint_path(run).is_file()


def run_is_active(run: RunSpec) -> bool:
    payload = read_json(run.state_path)
    attempts = payload.get("attempts") or []
    for attempt in attempts:
        if process_alive(attempt.get("pid")) or process_alive(attempt.get("train_pid")):
            return True
    probe = subprocess.run(
        ["pgrep", "-af", run.exp_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return False
    for line in probe.stdout.splitlines():
        if "pgrep -af" not in line and run.exp_name in line:
            return True
    return False


def diag_is_active(candidate_id: str, stage: str) -> bool:
    probe = subprocess.run(
        ["pgrep", "-af", f"diag-worker --stage {stage} --candidate-id {candidate_id}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return False
    for line in probe.stdout.splitlines():
        if "pgrep -af" not in line and "diag-worker" in line and candidate_id in line:
            return True
    return False


def normalized_train_status(run: RunSpec) -> str:
    payload = read_json(run.state_path)
    raw = payload.get("status", "missing")
    if raw == "success" and checkpoint_path(run).is_file():
        return "success"
    if raw == "running" and not run_is_active(run):
        if final_metric(run) is not None and checkpoint_path(run).is_file():
            return "success"
        return "stale_incomplete"
    return raw


def final_metric(run: RunSpec) -> tuple[float, float, float, float] | None:
    paths = [run.exp_dir / "train.log", run.exp_dir / "test.log"]
    paths.extend(sorted((REPO / "exp" / run.dataset).glob(f"{run.exp_name}_attempt*/train.log")))
    paths.extend(sorted((REPO / "exp" / run.dataset).glob(f"{run.exp_name}_attempt*/test.log")))
    for path in paths:
        matches = FINAL_RE.findall(read_tail(path))
        if matches:
            return tuple(float(value) for value in matches[-1])
    return None


def training_tasks_for_stage(stage: str) -> list[RunSpec]:
    refs = build_references()
    cands = [item for item in build_candidates() if item.is_available]
    if stage == "short":
        runs = [short_reference_run(ref) for ref in refs]
        runs.extend(short_candidate_run(cand) for cand in cands)
        return sorted(runs, key=lambda item: (item.shot, item.dataset, item.split, item.role, item.run_key))
    if stage == "reference-full":
        runs = []
        for ref in refs:
            short_run = short_reference_run(ref)
            ckpt = checkpoint_path(short_run)
            full_run = full_reference_run(ref)
            if ckpt.is_file():
                full_run = RunSpec(**{**asdict(full_run), "resume_from": str(ckpt)})
            runs.append(full_run)
        return sorted(runs, key=lambda item: item.run_key)
    if stage == "full":
        rows = read_csv(RESULT_DIR / "top3_frontier.csv")
        spec_map = {spec.candidate_id: spec for spec in cands}
        short_map = {run.run_key: run for run in (short_candidate_run(spec) for spec in cands)}
        runs: list[RunSpec] = []
        for row in rows:
            cid = row["candidate_id"]
            spec = spec_map.get(cid)
            if spec is None:
                continue
            short_run = short_map[run_key_for_candidate(spec, "short5")]
            ckpt = checkpoint_path(short_run)
            resume_from = str(ckpt) if ckpt.is_file() else ""
            runs.append(full_candidate_run(spec, resume_from=resume_from))
        return sorted(runs, key=lambda item: (item.shot, item.dataset, item.split, item.run_key))
    if stage == "analysis-full-all":
        short_map = {spec.candidate_id: short_candidate_run(spec) for spec in cands}
        selected = {row["candidate_id"] for row in read_csv(RESULT_DIR / "top3_frontier.csv")}
        runs = []
        for spec in cands:
            if spec.candidate_id in selected:
                continue
            ckpt = checkpoint_path(short_map[spec.candidate_id])
            runs.append(full_candidate_run(spec, resume_from=str(ckpt) if ckpt.is_file() else ""))
        return sorted(runs, key=lambda item: (item.shot, item.dataset, item.split, item.run_key))
    raise ValueError(f"unknown training stage: {stage}")


def status_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stage in ("short", "reference-full", "full", "analysis-full-all"):
        try:
            tasks = training_tasks_for_stage(stage)
        except Exception:
            tasks = []
        for run in tasks:
            rows.append(
                {
                    "stage": stage,
                    "run_key": run.run_key,
                    "pool_id": run.pool_id,
                    "shot": run.shot,
                    "dataset": run.dataset,
                    "split": run.split,
                    "role": run.role,
                    "family": run.family,
                    "action_name": run.action_name,
                    "config": run.config,
                    "status": normalized_train_status(run),
                    "checkpoint_exists": checkpoint_path(run).is_file(),
                    "metric_present": final_metric(run) is not None,
                    "exp_dir": str(run.exp_dir),
                }
            )
    return rows


def cmd_with_gpu(cmd: list[str], gpu: int) -> list[str]:
    return [str(gpu) if part == "{gpu}" else part for part in cmd]


def spawn_background(cmd: list[str], out_path: Path, gpu: int) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = "."
    env["PYTHONUNBUFFERED"] = "1"
    handle = out_path.open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    handle.close()
    return proc


def launch_train(args: argparse.Namespace) -> int:
    ensure_dirs()
    tasks = [
        task
        for task in training_tasks_for_stage(args.stage)
        if not train_finished(task) and not run_is_active(task)
    ]
    if args.only_pool:
        selected = set(args.only_pool.split(","))
        tasks = [task for task in tasks if task.pool_id in selected]
    tasks = tasks[: args.limit]
    if not tasks:
        print(json.dumps({"status": "nothing_to_launch", "stage": args.stage}, indent=2))
        return 0

    batch_tag = args.batch_tag or f"{TAG}_{args.stage}_b{int(time.time())}"
    pid_dir = LOG_DIR / f"pids_{batch_tag}"
    pid_dir.mkdir(parents=True, exist_ok=True)
    gpu_counts = {gpu: 0 for gpu in ALLOWED_GPUS}
    launches: list[dict[str, object]] = []
    for task in tasks:
        gpu = min(gpu_counts, key=lambda item: (gpu_counts[item], item))
        if gpu_counts[gpu] >= args.max_per_gpu:
            break
        gpu_counts[gpu] += 1
        cmd = cmd_with_gpu(train_command(task), gpu)
        out_path = LOG_DIR / f"{batch_tag}_{task.run_key}.train.out"
        print(f"[{now()}] launch train stage={args.stage} gpu={gpu} run_key={task.run_key}")
        print(f"  cmd: {command_text_with_env(cmd, gpu)}")
        print(f"  out: {out_path}")
        if args.dry_run:
            launches.append(
                {
                    "batch_tag": batch_tag,
                    "stage": args.stage,
                    "run_key": task.run_key,
                    "pool_id": task.pool_id,
                    "gpu": gpu,
                    "pid": "",
                    "alive_after_submit": "",
                    "out_path": str(out_path),
                    "pid_path": str(pid_dir / f"{task.run_key}.pid"),
                    "command": cmd,
                    "command_with_env": command_text_with_env(cmd, gpu),
                    "dry_run": True,
                }
            )
            continue
        proc = spawn_background(cmd, out_path, gpu)
        time.sleep(2)
        alive = proc.poll() is None
        pid_path = pid_dir / f"{task.run_key}.pid"
        pid_path.write_text(str(proc.pid) + "\n", encoding="utf-8")
        record = {
            "batch_tag": batch_tag,
            "stage": args.stage,
            "run_key": task.run_key,
            "pool_id": task.pool_id,
            "gpu": gpu,
            "pid": proc.pid,
            "alive_after_submit": alive,
            "out_path": str(out_path),
            "pid_path": str(pid_path),
            "command": cmd,
            "command_with_env": command_text_with_env(cmd, gpu),
            "submitted_at": now(),
        }
        launches.append(record)
        if not alive:
            (LOG_DIR / f"failed_submit_{batch_tag}.json").write_text(
                json.dumps(launches, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps({"status": "submit_failed", "record": record}, indent=2))
            return 2
    (LOG_DIR / f"launch_{batch_tag}.json").write_text(
        json.dumps(launches, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "submitted", "batch_tag": batch_tag, "launches": launches}, indent=2))
    return 0


def plan(args: argparse.Namespace) -> int:
    ensure_dirs()
    refs = build_references()
    cands = build_candidates()
    pools = candidates_by_pool(available_only=False)
    write_csv(RESULT_DIR / "reference_pool.csv", [asdict(ref) for ref in refs])
    cand_rows = []
    for cand in cands:
        row = asdict(cand)
        row["available"] = cand.is_available
        cand_rows.append(row)
    write_csv(RESULT_DIR / "candidate_pool.csv", cand_rows)
    pool_rows = []
    for pid, rows in sorted(pools.items()):
        pool_rows.append(
            {
                "pool_id": pid,
                "candidate_count_total": len(rows),
                "candidate_count_available": sum(1 for item in rows if item.is_available),
                "candidate_pool_hash": candidate_pool_hash(rows),
                "unavailable": ";".join(f"{item.candidate_id}:{item.unavailable_reason}" for item in rows if not item.is_available),
            }
        )
    write_csv(RESULT_DIR / "candidate_pool_summary.csv", pool_rows)
    write_csv(RESULT_DIR / "training_status.csv", status_rows())
    print(f"wrote plan under {RESULT_DIR}")
    return 0


def load_pair_diag_module():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import torch
    import torch.utils.data
    import scripts.route23_p2_pair_diag as pair_diag
    from pointcept.datasets import build_dataset

    return torch, pair_diag, build_dataset


def diag_output_path(stage: str, candidate_id: str) -> Path:
    return RESULT_DIR / "diagnostics" / stage / f"{candidate_id}.csv"


def diag_worker(args: argparse.Namespace) -> int:
    ensure_dirs()
    torch, pair_diag, build_dataset = load_pair_diag_module()
    cand_map = {spec.candidate_id: spec for spec in build_candidates() if spec.is_available}
    ref_map = reference_by_pool()
    spec = cand_map[args.candidate_id]
    ref = ref_map[spec.pool_id]
    if args.stage == "short":
        ref_run = short_reference_run(ref)
        cand_run = short_candidate_run(spec)
    elif args.stage == "full":
        ref_run = full_reference_run(ref)
        cand_run = full_candidate_run(spec)
    else:
        raise ValueError(f"unknown diag stage: {args.stage}")
    ref_ckpt = checkpoint_path(ref_run)
    cand_ckpt = checkpoint_path(cand_run)
    if not ref_ckpt.is_file():
        raise FileNotFoundError(f"reference checkpoint missing: {ref_ckpt}")
    if not cand_ckpt.is_file():
        raise FileNotFoundError(f"candidate checkpoint missing: {cand_ckpt}")
    ref_cfg_path = config_path(ref_run)
    cand_cfg_path = config_path(cand_run)
    ref_cfg = pair_diag.load_cfg(str(ref_cfg_path), str(ref_ckpt))
    cand_cfg = pair_diag.load_cfg(str(cand_cfg_path), str(cand_ckpt))
    loader = torch.utils.data.DataLoader(
        build_dataset(ref_cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )
    ref_model = pair_diag.load_model(ref_cfg)
    cand_model = pair_diag.load_model(cand_cfg)
    sums: dict[str, float] = {}
    total = 0.0
    scene_count = 0
    for idx, batch in enumerate(loader):
        if idx >= args.max_val_batches:
            break
        ref_prob = pair_diag.infer_scene(ref_model, ref_cfg, batch[0])
        cand_prob = pair_diag.infer_scene(cand_model, cand_cfg, batch[0])
        metrics = pair_diag.pair_metrics(ref_prob, cand_prob, int(ref_cfg.data.num_bases))
        n_points = metrics.pop("n")
        total += n_points
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value) * n_points
        scene_count += 1
        del ref_prob, cand_prob
        torch.cuda.empty_cache()
    del ref_model, cand_model
    torch.cuda.empty_cache()
    row: dict[str, object] = {
        "diag_stage": args.stage,
        "tag": TAG,
        "pool_id": spec.pool_id,
        "candidate_id": spec.candidate_id,
        "shot": spec.shot,
        "dataset": spec.dataset,
        "split": spec.split,
        "family": spec.family,
        "candidate": spec.candidate_name,
        "reference_name": ref.reference_name,
        "qcore": spec.qcore,
        "scene_count": scene_count,
        "sampled_points": int(total),
        "max_val_batches": args.max_val_batches,
        "uses_metric_feedback_for_route": False,
        "forbidden_inputs_excluded": ";".join(FORBIDDEN_INPUTS),
        "reference_checkpoint": str(ref_ckpt),
        "candidate_checkpoint": str(cand_ckpt),
    }
    for key, value in sums.items():
        row[key] = value / total if total else float("nan")
    out = diag_output_path(args.stage, spec.candidate_id)
    write_csv(out, [row])
    print(f"wrote {out}")
    return 0


def diag_tasks_for_stage(stage: str) -> list[CandidateSpec]:
    cands = [spec for spec in build_candidates() if spec.is_available]
    if stage == "short":
        refs = reference_by_pool()
        cands = [
            spec
            for spec in cands
            if train_finished(short_reference_run(refs[spec.pool_id]))
            and train_finished(short_candidate_run(spec))
        ]
    if stage == "full":
        top3 = {row["candidate_id"] for row in read_csv(RESULT_DIR / "top3_frontier.csv")}
        cands = [spec for spec in cands if spec.candidate_id in top3]
    if stage == "analysis-full-all":
        stage = "full"
    return sorted(cands, key=lambda item: (item.shot, item.dataset, item.split, item.candidate_id))


def launch_diag(args: argparse.Namespace) -> int:
    ensure_dirs()
    stage = "full" if args.stage == "analysis-full-all" else args.stage
    tasks = [
        spec
        for spec in diag_tasks_for_stage(args.stage)
        if not diag_output_path(stage, spec.candidate_id).is_file()
        and not diag_is_active(spec.candidate_id, stage)
    ][: args.limit]
    if not tasks:
        print(json.dumps({"status": "nothing_to_launch", "stage": args.stage}, indent=2))
        return 0
    batch_tag = args.batch_tag or f"{TAG}_{args.stage}_diag_b{int(time.time())}"
    pid_dir = LOG_DIR / f"pids_{batch_tag}"
    pid_dir.mkdir(parents=True, exist_ok=True)
    gpu_counts = {gpu: 0 for gpu in ALLOWED_GPUS}
    launches: list[dict[str, object]] = []
    for spec in tasks:
        gpu = min(gpu_counts, key=lambda item: (gpu_counts[item], item))
        if gpu_counts[gpu] >= args.max_per_gpu:
            break
        gpu_counts[gpu] += 1
        cmd = [
            PYTHON,
            str(Path(__file__).resolve()),
            "diag-worker",
            "--stage",
            stage,
            "--candidate-id",
            spec.candidate_id,
            "--max-val-batches",
            str(args.max_val_batches),
        ]
        out_path = LOG_DIR / f"{batch_tag}_{spec.candidate_id}.diag.out"
        print(f"[{now()}] launch diag stage={stage} gpu={gpu} candidate={spec.candidate_id}")
        print(f"  cmd: {command_text_with_env(cmd, gpu)}")
        print(f"  out: {out_path}")
        if args.dry_run:
            launches.append(
                {
                    "batch_tag": batch_tag,
                    "stage": stage,
                    "candidate_id": spec.candidate_id,
                    "pool_id": spec.pool_id,
                    "gpu": gpu,
                    "pid": "",
                    "alive_after_submit": "",
                    "out_path": str(out_path),
                    "pid_path": str(pid_dir / f"{spec.candidate_id}.pid"),
                    "command": cmd,
                    "command_with_env": command_text_with_env(cmd, gpu),
                    "dry_run": True,
                }
            )
            continue
        proc = spawn_background(cmd, out_path, gpu)
        time.sleep(2)
        alive = proc.poll() is None
        pid_path = pid_dir / f"{spec.candidate_id}.pid"
        pid_path.write_text(str(proc.pid) + "\n", encoding="utf-8")
        record = {
            "batch_tag": batch_tag,
            "stage": stage,
            "candidate_id": spec.candidate_id,
            "pool_id": spec.pool_id,
            "gpu": gpu,
            "pid": proc.pid,
            "alive_after_submit": alive,
            "out_path": str(out_path),
            "pid_path": str(pid_path),
            "command": cmd,
            "command_with_env": command_text_with_env(cmd, gpu),
            "submitted_at": now(),
        }
        launches.append(record)
        if not alive:
            print(json.dumps({"status": "submit_failed", "record": record}, indent=2))
            return 2
    (LOG_DIR / f"launch_{batch_tag}.json").write_text(
        json.dumps(launches, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "submitted", "batch_tag": batch_tag, "launches": launches}, indent=2))
    return 0


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, ""))
    except ValueError:
        return default


def gate_pass(row: dict[str, str]) -> bool:
    return (
        int(float(row.get("qcore", "0"))) == 1
        and GATE["delta_mass_min"] <= f(row, "delta_novel_mass") < GATE["delta_mass_max"]
        and GATE["delta_ent_min"] <= f(row, "delta_entropy") < GATE["delta_ent_max"]
        and f(row, "delta_abs_margin") > GATE["delta_margin_min"]
        and f(row, "base_to_novel_ratio") < GATE["rb2n_max"]
        and f(row, "high_conf_base_flip_ratio") < GATE["rhbf_max"]
    )


def route_score(row: dict[str, str]) -> float:
    return (
        -f(row, "delta_novel_mass")
        - f(row, "delta_entropy")
        + f(row, "delta_abs_margin")
        - f(row, "base_to_novel_ratio")
        - f(row, "high_conf_base_flip_ratio")
        - 0.25 * f(row, "disagreement_ratio")
    )


def violation_terms(row: dict[str, str]) -> tuple[int, float]:
    terms: list[float] = []
    qcore = int(float(row.get("qcore", "0"))) == 1
    terms.append(0.0 if qcore else 1.0)
    dm = f(row, "delta_novel_mass")
    de = f(row, "delta_entropy")
    margin = f(row, "delta_abs_margin")
    b2n = f(row, "base_to_novel_ratio")
    hbf = f(row, "high_conf_base_flip_ratio")
    terms.append(max(0.0, GATE["delta_mass_min"] - dm) / 0.10 + max(0.0, dm - (-1e-12)) / 0.10)
    terms.append(max(0.0, GATE["delta_ent_min"] - de) / 0.20 + max(0.0, de - (-1e-12)) / 0.20)
    terms.append(max(0.0, GATE["delta_margin_min"] + 1e-12 - margin) / 0.10)
    terms.append(max(0.0, b2n - GATE["rb2n_max"]) / max(GATE["rb2n_max"], 1e-12))
    terms.append(max(0.0, hbf - GATE["rhbf_max"]) / max(GATE["rhbf_max"], 1e-12))
    count = sum(1 for item in terms if item > 0)
    distance = sum(terms)
    return count, distance


def read_diag_stage(stage: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted((RESULT_DIR / "diagnostics" / stage).glob("*.csv")):
        rows.extend(read_csv(path))
    return rows


def combine_short_diagnostics() -> int:
    rows = read_diag_stage("short")
    write_csv(RESULT_DIR / "short_diagnostics.csv", rows)
    expected = len([spec for spec in build_candidates() if spec.is_available])
    print(json.dumps({"short_diag_rows": len(rows), "expected": expected}, indent=2))
    return 0 if len(rows) == expected else 2


def route_short() -> int:
    ensure_dirs()
    rows = read_csv(RESULT_DIR / "short_diagnostics.csv") or read_diag_stage("short")
    if not rows:
        raise FileNotFoundError("short diagnostics missing")
    refs = reference_by_pool()
    cands_all = candidates_by_pool(available_only=False)
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["pool_id"], []).append(row)
    top_rows: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []
    for pid, group in sorted(groups.items()):
        activated = [row for row in group if gate_pass(row)]
        activated = sorted(activated, key=lambda row: (-route_score(row), row["candidate_id"]))
        reserve = [row for row in group if not gate_pass(row)]
        reserve = sorted(
            reserve,
            key=lambda row: (
                -int(float(row.get("qcore", "0"))),
                violation_terms(row)[0],
                violation_terms(row)[1],
                -route_score(row),
                row["candidate"],
                row["candidate_id"],
            ),
        )
        top3 = (activated[:K_FRONTIER] + reserve)[:K_FRONTIER]
        for rank, row in enumerate(top3, start=1):
            violations, distance = violation_terms(row)
            top_rows.append(
                {
                    "pool_id": pid,
                    "top3_rank": rank,
                    "candidate_id": row["candidate_id"],
                    "shot": row["shot"],
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "family": row["family"],
                    "candidate": row["candidate"],
                    "short_gate_pass": gate_pass(row),
                    "short_score": f"{route_score(row):.8f}",
                    "reserve_violation_count": violations,
                    "reserve_violation_distance": f"{distance:.8f}",
                    "selection_source": "activated" if gate_pass(row) else "reserve",
                    "forbidden_inputs_excluded": ";".join(FORBIDDEN_INPUTS),
                }
            )
        manifest_rows.append(
            {
                "protocol": "LiBRA-3D-5E-K3-FR",
                "tag": TAG,
                "pool_id": pid,
                "candidate_pool_hash": candidate_pool_hash(cands_all.get(pid, [])),
                "short_epoch": SHORT_EPOCH,
                "full_epoch": FULL_EPOCH,
                "K": K_FRONTIER,
                "reference_action": refs[pid].reference_name,
                "candidate_count_available": len(group),
                "activated_count_short": len(activated),
                "top3": [
                    {
                        "rank": idx + 1,
                        "candidate_id": row["candidate_id"],
                        "candidate": row["candidate"],
                        "family": row["family"],
                        "short_gate_pass": gate_pass(row),
                        "short_score": route_score(row),
                    }
                    for idx, row in enumerate(top3)
                ],
                "final_deployed_action": "",
                "full_reroute_diagnostics": [],
                "forbidden_input_flags": {key: False for key in FORBIDDEN_INPUTS},
                "route_locked_before_final_metrics": True,
            }
        )
    write_csv(RESULT_DIR / "top3_frontier.csv", top_rows)
    with (RESULT_DIR / "route_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {RESULT_DIR / 'top3_frontier.csv'} and route_manifest.jsonl")
    return 0


def route_final() -> int:
    rows = read_diag_stage("full")
    if not rows:
        raise FileNotFoundError("full diagnostics missing")
    write_csv(RESULT_DIR / "full_top3_diagnostics.csv", rows)
    by_pool: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_pool.setdefault(row["pool_id"], []).append(row)
    current = []
    for line in (RESULT_DIR / "route_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            current.append(json.loads(line))
    out_rows = []
    for item in current:
        pid = item["pool_id"]
        full_rows = by_pool.get(pid, [])
        activated = [row for row in full_rows if gate_pass(row)]
        if activated:
            chosen = max(activated, key=lambda row: (route_score(row), row["candidate_id"]))
            veto_triggered = (
                NOVEL_CONTRACTION_VETO
                and f(chosen, "delta_novel_mass") < NOVEL_CONTRACTION_THRESHOLD
            )
            if veto_triggered:
                deployed = "reference"
                deployed_action = item["reference_action"]
                deployed_source = "reference_fallback_novel_contraction_veto"
                deployed_reason = (
                    f"delta_novel_mass={f(chosen, 'delta_novel_mass'):.6f} "
                    f"< {NOVEL_CONTRACTION_THRESHOLD:.6f}"
                )
            else:
                deployed = chosen["candidate_id"]
                deployed_action = chosen["candidate"]
                deployed_source = "full_gate"
                deployed_reason = "full_gate_pass"
        else:
            deployed = "reference"
            deployed_action = item["reference_action"]
            deployed_source = "reference_fallback"
            deployed_reason = "no_full_gate_candidate"
        item["full_reroute_diagnostics"] = [
            {
                "candidate_id": row["candidate_id"],
                "candidate": row["candidate"],
                "family": row["family"],
                "full_gate_pass": gate_pass(row),
                "novel_contraction_veto_triggered": (
                    NOVEL_CONTRACTION_VETO
                    and gate_pass(row)
                    and f(row, "delta_novel_mass") < NOVEL_CONTRACTION_THRESHOLD
                ),
                "full_score": route_score(row),
                "delta_novel_mass": f(row, "delta_novel_mass"),
                "delta_entropy": f(row, "delta_entropy"),
                "delta_abs_margin": f(row, "delta_abs_margin"),
                "rb2n": f(row, "base_to_novel_ratio"),
                "rhbf": f(row, "high_conf_base_flip_ratio"),
                "rdis": f(row, "disagreement_ratio"),
                "qcore": int(float(row.get("qcore", "0"))),
            }
            for row in sorted(full_rows, key=lambda row: row["candidate_id"])
        ]
        item["final_deployed_candidate_id"] = deployed
        item["final_deployed_action"] = deployed_action
        item["final_deployed_source"] = deployed_source
        item["final_deployed_reason"] = deployed_reason
        item["novel_contraction_veto_enabled"] = NOVEL_CONTRACTION_VETO
        item["novel_contraction_threshold"] = NOVEL_CONTRACTION_THRESHOLD
        item["route_locked_before_final_metrics"] = True
        out_rows.append(item)
    with (RESULT_DIR / "route_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"updated {RESULT_DIR / 'route_manifest.jsonl'}")
    return 0


def pool_run_lookup() -> dict[str, dict[str, RunSpec]]:
    cands = [spec for spec in build_candidates() if spec.is_available]
    refs = build_references()
    lookup: dict[str, dict[str, RunSpec]] = {}
    for ref in refs:
        lookup.setdefault(ref.pool_id, {})["reference"] = full_reference_run(ref)
    for spec in cands:
        lookup.setdefault(spec.pool_id, {})[spec.candidate_id] = full_candidate_run(spec)
    return lookup


def write_final_metrics() -> int:
    manifest = [json.loads(line) for line in (RESULT_DIR / "route_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lookup = pool_run_lookup()
    rows = []
    for item in manifest:
        pid = item["pool_id"]
        candidate_id = item.get("final_deployed_candidate_id") or "reference"
        run = lookup[pid][candidate_id]
        metric = final_metric(run)
        rows.append(
            {
                "protocol": "LiBRA-3D-5E-K3-FR",
                "tag": TAG,
                "pool_id": pid,
                "shot": run.shot,
                "dataset": run.dataset,
                "split": run.split,
                "deployed_candidate_id": candidate_id,
                "deployed_action": item.get("final_deployed_action", ""),
                "deployed_source": item.get("final_deployed_source", ""),
                "mIoU": f"{metric[0]:.4f}" if metric else "",
                "Base": f"{metric[1]:.4f}" if metric else "",
                "Novel": f"{metric[2]:.4f}" if metric else "",
                "HM": f"{metric[3]:.4f}" if metric else "",
                "metric_status": "ok" if metric else "missing_metric",
                "metric_read_after_route_manifest": True,
                "checkpoint": str(checkpoint_path(run)),
            }
        )
    write_csv(RESULT_DIR / "final_metrics.csv", rows)
    return 0 if all(row["metric_status"] == "ok" for row in rows) else 3


def seconds_between(start: str, end: str) -> float | None:
    try:
        return (time.mktime(time.strptime(end, "%Y-%m-%d %H:%M:%S")) - time.mktime(time.strptime(start, "%Y-%m-%d %H:%M:%S")))
    except Exception:
        return None


def run_wall_seconds(run: RunSpec) -> float | None:
    payload = read_json(run.state_path)
    attempts = payload.get("attempts") or []
    total = 0.0
    seen = False
    for attempt in attempts:
        start = attempt.get("started_at")
        end = attempt.get("finished_at")
        if start and end:
            delta = seconds_between(str(start), str(end))
            if delta is not None and delta >= 0:
                total += delta
                seen = True
    return total if seen else None


def wall_sample_keys(run: RunSpec) -> list[tuple[str, str, str, str]]:
    shot = str(run.shot)
    return [
        (run.stage, run.role, run.dataset, shot),
        (run.stage, run.role, run.dataset, "*"),
        (run.stage, run.role, "*", shot),
        (run.stage, run.role, "*", "*"),
        (run.stage, "*", "*", "*"),
    ]


def build_wall_sample_index() -> dict[tuple[str, str, str, str], list[float]]:
    samples: dict[tuple[str, str, str, str], list[float]] = {}
    refs = build_references()
    cands = [spec for spec in build_candidates() if spec.is_available]
    runs: list[RunSpec] = []
    for ref in refs:
        runs.extend([short_reference_run(ref), full_reference_run(ref)])
    for spec in cands:
        runs.extend([short_candidate_run(spec), full_candidate_run(spec)])
    for run in runs:
        wall = run_wall_seconds(run)
        if wall is None:
            continue
        for key in wall_sample_keys(run):
            samples.setdefault(key, []).append(wall)
    return samples


def cost_wall_seconds(run: RunSpec, samples: dict[tuple[str, str, str, str], list[float]]) -> tuple[float | None, str, str, int]:
    measured = run_wall_seconds(run)
    if measured is not None:
        return measured, "measured", "supervisor_state", 1
    sources = [
        ("same_stage_role_dataset_shot", (run.stage, run.role, run.dataset, str(run.shot))),
        ("same_stage_role_dataset", (run.stage, run.role, run.dataset, "*")),
        ("same_stage_role_shot", (run.stage, run.role, "*", str(run.shot))),
        ("same_stage_role", (run.stage, run.role, "*", "*")),
        ("same_stage", (run.stage, "*", "*", "*")),
    ]
    for source, key in sources:
        vals = samples.get(key) or []
        if vals:
            return sum(vals) / len(vals), "estimated", source, len(vals)
    return None, "missing", "", 0


def write_cost_accounting() -> int:
    rows: list[dict[str, object]] = []
    cands = [spec for spec in build_candidates() if spec.is_available]
    refs = build_references()
    top3 = {row["candidate_id"] for row in read_csv(RESULT_DIR / "top3_frontier.csv")}
    wall_samples = build_wall_sample_index()
    for ref in refs:
        for run, scope in [(short_reference_run(ref), "common_reference_short"), (full_reference_run(ref), "common_reference_full")]:
            wall, value_type, estimate_source, estimate_n = cost_wall_seconds(run, wall_samples)
            rows.append(
                {
                    "scope": scope,
                    "stage": run.stage,
                    "pool_id": run.pool_id,
                    "run_key": run.run_key,
                    "role": run.role,
                    "candidate_id": "reference",
                    "dataset": run.dataset,
                    "shot": run.shot,
                    "split": run.split,
                    "included_in_deploy_cost": False,
                    "included_in_train_all_cost": False,
                    "epoch": run.epoch,
                    "batch_size": BATCH_SIZE,
                    "gpu_hours": f"{wall / 3600.0:.6f}" if wall is not None else "",
                    "cost_value_type": value_type,
                    "estimate_source": estimate_source,
                    "estimate_sample_count": estimate_n,
                    "status": read_json(run.state_path).get("status", "missing"),
                }
            )
    for spec in cands:
        short = short_candidate_run(spec)
        full = full_candidate_run(spec)
        for run, included_deploy, scope in [
            (short, True, "deploy_candidate_short"),
            (full, spec.candidate_id in top3, "deploy_top3_full" if spec.candidate_id in top3 else "analysis_only_full"),
        ]:
            wall, value_type, estimate_source, estimate_n = cost_wall_seconds(run, wall_samples)
            rows.append(
                {
                    "scope": scope,
                    "stage": run.stage,
                    "pool_id": run.pool_id,
                    "run_key": run.run_key,
                    "role": run.role,
                    "candidate_id": spec.candidate_id,
                    "dataset": run.dataset,
                    "shot": run.shot,
                    "split": run.split,
                    "included_in_deploy_cost": included_deploy,
                    "included_in_train_all_cost": run.stage == "full20_candidate",
                    "epoch": run.epoch,
                    "batch_size": BATCH_SIZE,
                    "gpu_hours": f"{wall / 3600.0:.6f}" if wall is not None else "",
                    "cost_value_type": value_type,
                    "estimate_source": estimate_source,
                    "estimate_sample_count": estimate_n,
                    "status": read_json(run.state_path).get("status", "missing"),
                }
            )
    deploy = sum(float(row["gpu_hours"]) for row in rows if row["included_in_deploy_cost"] and row["gpu_hours"] != "")
    train_all = sum(float(row["gpu_hours"]) for row in rows if row["included_in_train_all_cost"] and row["gpu_hours"] != "")
    deploy_measured = sum(
        float(row["gpu_hours"])
        for row in rows
        if row["included_in_deploy_cost"] and row["gpu_hours"] != "" and row.get("cost_value_type") == "measured"
    )
    train_all_measured = sum(
        float(row["gpu_hours"])
        for row in rows
        if row["included_in_train_all_cost"] and row["gpu_hours"] != "" and row.get("cost_value_type") == "measured"
    )
    rows.append(
        {
            "scope": "summary",
            "stage": "summary",
            "pool_id": "all",
            "run_key": "summary",
            "role": "",
            "candidate_id": "",
            "dataset": "",
            "shot": "",
            "split": "",
            "included_in_deploy_cost": "",
            "included_in_train_all_cost": "",
            "epoch": "",
            "batch_size": BATCH_SIZE,
            "gpu_hours": "",
            "C_deploy_gpu_hours": f"{deploy:.6f}" if deploy else "",
            "C_train_all_gpu_hours": f"{train_all:.6f}" if train_all else "",
            "C_deploy_measured_gpu_hours": f"{deploy_measured:.6f}" if deploy_measured else "",
            "C_train_all_measured_gpu_hours": f"{train_all_measured:.6f}" if train_all_measured else "",
            "reduction": f"{1.0 - deploy / train_all:.6f}" if deploy and train_all else "",
            "cost_value_type": "measured_plus_estimated",
            "estimate_source": "missing runs estimated from completed same-stage samples",
            "estimate_sample_count": "",
            "status": "estimated" if deploy and train_all else "partial",
        }
    )
    write_csv(RESULT_DIR / "cost_accounting.csv", rows)
    return 0


def write_topk_oracle_analysis() -> int:
    top3_rows = read_csv(RESULT_DIR / "top3_frontier.csv")
    top3_by_pool: dict[str, set[str]] = {}
    for row in top3_rows:
        top3_by_pool.setdefault(row["pool_id"], set()).add(row["candidate_id"])
    candidate_specs = {spec.candidate_id: spec for spec in build_candidates() if spec.is_available}
    full_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    groups = candidates_by_pool(available_only=True)
    refs = reference_by_pool()
    for pid, specs in sorted(groups.items()):
        ref_run = full_reference_run(refs[pid])
        ref_metric = final_metric(ref_run)
        ref_hm = ref_metric[3] if ref_metric else None
        metric_rows = []
        for spec in specs:
            run = full_candidate_run(spec)
            metric = final_metric(run)
            row = {
                "pool_id": pid,
                "candidate_id": spec.candidate_id,
                "candidate": spec.candidate_name,
                "family": spec.family,
                "top3_selected": spec.candidate_id in top3_by_pool.get(pid, set()),
                "mIoU": metric[0] if metric else None,
                "Base": metric[1] if metric else None,
                "Novel": metric[2] if metric else None,
                "HM": metric[3] if metric else None,
                "reference_HM": ref_hm,
                "analysis_only": True,
                "metric_status": "ok" if metric else "missing_metric",
            }
            metric_rows.append(row)
            full_rows.append({k: ("" if v is None else f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
        available_metrics = [row for row in metric_rows if row["HM"] is not None]
        if available_metrics:
            ranked = sorted(available_metrics, key=lambda row: float(row["HM"]), reverse=True)
            best = ranked[0]
            top3 = top3_by_pool.get(pid, set())
            best_rank_in_top3 = next(
                (idx for idx, row in enumerate(ranked, start=1) if row["candidate_id"] in top3 and row["candidate_id"] == best["candidate_id"]),
                None,
            )
            selected_hms = [float(row["HM"]) for row in ranked if row["candidate_id"] in top3]
            best_top3_hm = max(selected_hms) if selected_hms else None
            summary_rows.append(
                {
                    "pool_id": pid,
                    "shot": refs[pid].shot,
                    "dataset": refs[pid].dataset,
                    "split": refs[pid].split,
                    "candidate_count_with_metrics": len(available_metrics),
                    "oracle_best_candidate_id": best["candidate_id"],
                    "oracle_best_HM": f"{float(best['HM']):.4f}",
                    "reference_HM": f"{ref_hm:.4f}" if ref_hm is not None else "",
                    "oracle_best_in_top1": best["candidate_id"] in {row["candidate_id"] for row in top3_rows if row["pool_id"] == pid and str(row["top3_rank"]) == "1"},
                    "oracle_best_in_top2": best["candidate_id"] in {row["candidate_id"] for row in top3_rows if row["pool_id"] == pid and int(row["top3_rank"]) <= 2},
                    "oracle_best_in_top3": best["candidate_id"] in top3,
                    "best_top3_HM": f"{best_top3_hm:.4f}" if best_top3_hm is not None else "",
                    "top3_oracle_gap": f"{(float(best['HM']) - best_top3_hm):.4f}" if best_top3_hm is not None else "",
                    "analysis_only": True,
                }
            )
        else:
            summary_rows.append(
                {
                    "pool_id": pid,
                    "shot": refs[pid].shot,
                    "dataset": refs[pid].dataset,
                    "split": refs[pid].split,
                    "candidate_count_with_metrics": 0,
                    "oracle_best_candidate_id": "",
                    "oracle_best_HM": "",
                    "reference_HM": f"{ref_hm:.4f}" if ref_hm is not None else "",
                    "oracle_best_in_top1": "",
                    "oracle_best_in_top2": "",
                    "oracle_best_in_top3": "",
                    "best_top3_HM": "",
                    "top3_oracle_gap": "",
                    "analysis_only": True,
                }
            )
    write_csv(RESULT_DIR / "topk_oracle_analysis_candidates.csv", full_rows)
    write_csv(RESULT_DIR / "topk_oracle_analysis.csv", summary_rows)
    return 0


def read_manifest_rows() -> list[dict]:
    path = RESULT_DIR / "route_manifest.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metric_hm_for_candidate(candidate_id: str) -> float | None:
    spec = next((item for item in build_candidates() if item.candidate_id == candidate_id), None)
    if spec is None:
        return None
    metric = final_metric(full_candidate_run(spec))
    return metric[3] if metric else None


def metric_hm_for_reference(pid: str) -> float | None:
    ref = reference_by_pool()[pid]
    metric = final_metric(full_reference_run(ref))
    return metric[3] if metric else None


def write_same_budget_baselines() -> int:
    short_rows = read_csv(RESULT_DIR / "short_diagnostics.csv")
    manifest = read_manifest_rows()
    if not short_rows:
        raise FileNotFoundError("short_diagnostics.csv missing")
    by_pool: dict[str, list[dict[str, str]]] = {}
    for row in short_rows:
        by_pool.setdefault(row["pool_id"], []).append(row)

    rng_seed = 59009009
    import random

    random.seed(rng_seed)

    def chosen_for_baseline(name: str, group: list[dict[str, str]]) -> list[str]:
        ordered = list(group)
        if name == "entropy-only top3":
            ordered.sort(key=lambda row: (f(row, "delta_entropy"), row["candidate"], row["candidate_id"]))
        elif name == "margin-only top3":
            ordered.sort(key=lambda row: (-f(row, "delta_abs_margin"), row["candidate"], row["candidate_id"]))
        elif name == "novel-mass-only top3":
            ordered.sort(key=lambda row: (abs(f(row, "delta_novel_mass")), row["candidate"], row["candidate_id"]))
        elif name == "short-lock no-FR":
            activated = [row for row in group if gate_pass(row)]
            if activated:
                best = max(activated, key=lambda row: (route_score(row), row["candidate_id"]))
                return [best["candidate_id"]]
            return []
        elif name == "5E-K3-FR":
            item = next((row for row in manifest if row["pool_id"] == group[0]["pool_id"]), None)
            if item and item.get("final_deployed_candidate_id") and item["final_deployed_candidate_id"] != "reference":
                return [item["final_deployed_candidate_id"]]
            return []
        elif name == "random top3":
            ordered = sorted(group, key=lambda row: row["candidate_id"])
            random.shuffle(ordered)
        else:
            raise KeyError(name)
        return [row["candidate_id"] for row in ordered[:K_FRONTIER]]

    rows: list[dict[str, object]] = []
    for baseline in [
        "random top3",
        "entropy-only top3",
        "margin-only top3",
        "novel-mass-only top3",
        "short-lock no-FR",
        "5E-K3-FR",
    ]:
        deployed_hms = []
        selected_counts = []
        missing = 0
        for pid, group in sorted(by_pool.items()):
            ref_hm = metric_hm_for_reference(pid)
            chosen_ids = chosen_for_baseline(baseline, group)
            chosen_hms = [metric_hm_for_candidate(cid) for cid in chosen_ids]
            chosen_hms_ok = [hm for hm in chosen_hms if hm is not None]
            if baseline in {"short-lock no-FR", "5E-K3-FR"}:
                deployed = chosen_hms_ok[0] if chosen_hms_ok else ref_hm
            else:
                deployed = max(chosen_hms_ok) if chosen_hms_ok else ref_hm
            if deployed is None:
                missing += 1
            else:
                deployed_hms.append(deployed)
            selected_counts.append(len(chosen_ids))
        rows.append(
            {
                "baseline": baseline,
                "type": "analysis-only same-budget" if baseline != "5E-K3-FR" else "deployable protocol",
                "pools": len(by_pool),
                "mean_selected_count": f"{sum(selected_counts)/len(selected_counts):.3f}" if selected_counts else "",
                "mean_deployed_HM": f"{sum(deployed_hms)/len(deployed_hms):.4f}" if deployed_hms else "",
                "missing_metric_pools": missing,
                "random_seed": rng_seed if baseline == "random top3" else "",
                "analysis_only": baseline != "5E-K3-FR",
                "note": "Metrics are read only after route freezing; same-budget baselines do not enter route-time decisions.",
            }
        )
    write_csv(RESULT_DIR / "same_budget_baselines.csv", rows)
    return 0


def write_readme() -> int:
    text = f"""# LiBRA-3D formal regis1 wrapper for GW-PTv3 comparison

Tag: `{TAG}`

Remote root: `{ROOT}`
Repo: `{REPO}`
Log dir: `{LOG_DIR}`
Result dir: `{RESULT_DIR}`

Protocol:
- formal pool: `{FORMAL_POOL}`
- dataset/shot/split: `{FORMAL_DATASET}` / `{FORMAL_SHOT}` / `{FORMAL_SPLIT}`
- frozen candidate count: `{len([item for item in build_candidates() if item.is_available])}`
- excluded from the historical LiBRA pool before running: `{','.join(sorted(FORMAL_EXCLUDED_CANDIDATES))}`
- short epoch: {SHORT_EPOCH}
- full epoch: {FULL_EPOCH}
- K: {K_FRONTIER}
- batch size: {BATCH_SIZE}
- rcpl chunk: {RCPL_CHUNK}
- allowed GPUs: {','.join(map(str, ALLOWED_GPUS))}

Gate:
`qcore=1; -0.10 <= delta_novel_mass < 0; -0.20 <= delta_entropy < 0; delta_abs_margin > 0; base_to_novel_ratio < 0.08; high_conf_base_flip_ratio < 0.05`.

Score:
`-delta_novel_mass - delta_entropy + delta_abs_margin - base_to_novel_ratio - high_conf_base_flip_ratio - 0.25*disagreement_ratio`.

Execution discipline:
- Each launch command prints the full command, GPU id, output path, PID path, and background PID.
- Commands set `CUDA_VISIBLE_DEVICES` to one of GPU {','.join(map(str, ALLOWED_GPUS))}.
- Blocking wait is allowed only after PID, log iteration/loss, and GPU load are confirmed.
- Full candidate training uses `--resume-from` the 5-epoch checkpoint when present; otherwise the resume field is empty and the task is recorded by its state file.

Current reproduction skeleton:
```bash
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
python scripts/libra3d_gwptv3_formal_regis1_protocol.py plan
python scripts/libra3d_gwptv3_formal_regis1_protocol.py launch-train --stage short --limit 4 --max-per-gpu 1
python scripts/libra3d_gwptv3_formal_regis1_protocol.py launch-diag --stage short --limit 4 --max-per-gpu 1
python scripts/libra3d_gwptv3_formal_regis1_protocol.py combine-short-diagnostics
python scripts/libra3d_gwptv3_formal_regis1_protocol.py route-short
python scripts/libra3d_gwptv3_formal_regis1_protocol.py launch-train --stage full --limit 4 --max-per-gpu 1
python scripts/libra3d_gwptv3_formal_regis1_protocol.py launch-diag --stage full --limit 4 --max-per-gpu 1
python scripts/libra3d_gwptv3_formal_regis1_protocol.py route-final
python scripts/libra3d_gwptv3_formal_regis1_protocol.py final-metrics
python scripts/libra3d_gwptv3_formal_regis1_protocol.py cost-accounting
python scripts/libra3d_gwptv3_formal_regis1_protocol.py oracle-analysis
python scripts/libra3d_gwptv3_formal_regis1_protocol.py same-budget-baselines
```
"""
    (RESULT_DIR / "README.md").write_text(text, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("launch-train")
    p.add_argument("--stage", choices=["short", "reference-full", "full", "analysis-full-all"], required=True)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--max-per-gpu", type=int, default=2)
    p.add_argument("--batch-tag", default="")
    p.add_argument("--only-pool", default="")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("launch-diag")
    p.add_argument("--stage", choices=["short", "full", "analysis-full-all"], required=True)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--max-per-gpu", type=int, default=2)
    p.add_argument("--batch-tag", default="")
    p.add_argument("--max-val-batches", type=int, default=12)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("diag-worker")
    p.add_argument("--stage", choices=["short", "full"], required=True)
    p.add_argument("--candidate-id", required=True)
    p.add_argument("--max-val-batches", type=int, default=12)
    sub.add_parser("combine-short-diagnostics")
    sub.add_parser("route-short")
    sub.add_parser("route-final")
    sub.add_parser("final-metrics")
    sub.add_parser("cost-accounting")
    sub.add_parser("oracle-analysis")
    sub.add_parser("same-budget-baselines")
    sub.add_parser("readme")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.cmd == "plan":
        return plan(args)
    if args.cmd == "launch-train":
        return launch_train(args)
    if args.cmd == "launch-diag":
        return launch_diag(args)
    if args.cmd == "diag-worker":
        return diag_worker(args)
    if args.cmd == "combine-short-diagnostics":
        return combine_short_diagnostics()
    if args.cmd == "route-short":
        return route_short()
    if args.cmd == "route-final":
        return route_final()
    if args.cmd == "final-metrics":
        return write_final_metrics()
    if args.cmd == "cost-accounting":
        return write_cost_accounting()
    if args.cmd == "oracle-analysis":
        return write_topk_oracle_analysis()
    if args.cmd == "same-budget-baselines":
        return write_same_budget_baselines()
    if args.cmd == "readme":
        return write_readme()
    if args.cmd == "status":
        write_csv(RESULT_DIR / "training_status.csv", status_rows())
        print(json.dumps({"result_dir": str(RESULT_DIR), "rows": len(status_rows())}, indent=2))
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
