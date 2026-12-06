#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path("/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.config import Config


ROOT = Path("/duqifei/duqifei/fewshot")
PY = Path("/duqifei/duqifei/.conda/envs/pointcept/bin/python")
LOG_DIR_DEFAULT = ROOT / "logs" / "route28_ahr_p1_zero_bp"

OOM_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "OutOfMemoryError",
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
)

FINAL_RE = re.compile(
    r"Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), "
    r"NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
)
VAL_RE = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"
)


@dataclass(frozen=True)
class Ref:
    config: Path
    weight: Path
    test_log: Path


def now() -> str:
    return time.strftime("%F %T")


def log_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {text}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def ref_paths(dataset: str, shot: int, split: str) -> Ref:
    if split != "regis1":
        raise ValueError("Route28 P1 currently supports regis1 only")
    if shot == 1:
        name = f"{dataset}_k1_baseline_original_{split}_route14_k1_baseline_guard_serial_gpu67_20260528_run1_bs12"
    elif shot == 5:
        name = f"{dataset}_k5_original_{split}_gfsvl_original_regis1_gpu67_20260525_run1_direct_bs12"
    else:
        raise ValueError(f"unsupported shot: {shot}")
    root = REPO / "exp" / dataset / name
    return Ref(root / "config.py", root / "model" / f"{split}_model_last.pth", root / "test.log")


def parse_metric(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
    matches = FINAL_RE.findall(text)
    if matches:
        m = matches[-1]
        return {"mIoU": float(m[0]), "Base": float(m[1]), "Novel": float(m[2]), "HM": float(m[3])}
    matches = VAL_RE.findall(text)
    if matches:
        m = matches[-1]
        return {"mIoU": float(m[0]), "Base": float(m[1]), "Novel": float(m[2]), "HM": float(m[3])}
    raise RuntimeError(f"no final metric found in {path}")


def load_compatible(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, object]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    raw = checkpoint["state_dict"]
    model_state = model.state_dict()
    weight = OrderedDict()
    skipped = []
    loaded = []
    for key, value in raw.items():
        if key.startswith("module."):
            key = key[7:]
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
            weight[key] = value
            loaded.append(key)
        else:
            skipped.append(key)
    info = model.load_state_dict(weight, strict=False)
    return {
        "loaded": len(loaded),
        "skipped": skipped[:20],
        "missing": list(info.missing_keys),
        "unexpected": list(info.unexpected_keys),
    }


def move_cuda(input_dict: dict[str, object]) -> dict[str, object]:
    out = {}
    for key, value in input_dict.items():
        out[key] = value.cuda(non_blocking=True) if isinstance(value, torch.Tensor) else value
    return out


def select_rows(feat: torch.Tensor, max_count: int) -> torch.Tensor:
    if feat.shape[0] <= max_count:
        return feat
    idx = torch.linspace(0, feat.shape[0] - 1, steps=max_count, device=feat.device).long()
    return feat.index_select(0, idx)


def collect_support_stats(
    cfg: Config,
    model: torch.nn.Module,
    split: str,
    *,
    max_novel_points: int,
    max_base_points: int,
) -> dict[str, torch.Tensor]:
    dataset = build_dataset(cfg.data[split])
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    num_bases = int(cfg.data.num_bases)
    num_novel = int(cfg.data.num_base_novels - cfg.data.num_bases)
    feat_dim = int(model.novel_seg_head.in_features)
    proto_sum = torch.zeros(num_novel, feat_dim, device="cuda")
    counts = torch.zeros(num_novel, device="cuda")
    novel_x = []
    novel_y = []
    base_x = []

    model.eval()
    with torch.no_grad():
        for input_dict in loader:
            input_dict = move_cuda(input_dict)
            point = model.backbone(Point(input_dict))
            feat = point.feat if isinstance(point, Point) else point
            segment = input_dict["segment"].long()

            for class_id_tensor in segment.unique():
                class_id = int(class_id_tensor.item())
                if class_id < 0:
                    continue
                mask = segment == class_id
                class_feat = feat[mask]
                if class_feat.numel() == 0:
                    continue
                if class_id >= num_bases and class_id < num_bases + num_novel:
                    novel_idx = class_id - num_bases
                    proto_sum[novel_idx] += class_feat.sum(dim=0)
                    counts[novel_idx] += class_feat.shape[0]
                    sampled = select_rows(class_feat, max_novel_points)
                    novel_x.append(sampled)
                    labels = torch.full((sampled.shape[0],), novel_idx, dtype=torch.long, device=sampled.device)
                    novel_y.append(labels)
                elif class_id < num_bases and max_base_points > 0:
                    base_x.append(select_rows(class_feat, max_base_points))

    return {
        "proto_sum": proto_sum,
        "counts": counts,
        "novel_x": torch.cat(novel_x, dim=0) if novel_x else torch.empty(0, feat_dim, device="cuda"),
        "novel_y": torch.cat(novel_y, dim=0) if novel_y else torch.empty(0, dtype=torch.long, device="cuda"),
        "base_x": torch.cat(base_x, dim=0) if base_x else torch.empty(0, feat_dim, device="cuda"),
    }


def solve_head(
    model: torch.nn.Module,
    stats: dict[str, torch.Tensor],
    action: str,
    *,
    gamma: float,
    lambda_blend: float,
) -> tuple[torch.Tensor, dict[str, object]]:
    num_novel = model.novel_seg_head.out_features
    feat_dim = model.novel_seg_head.in_features
    base_norm = model.seg_head.weight.detach().norm(dim=1).mean().clamp_min(1e-6)
    current = model.novel_seg_head.weight.detach().clone()
    counts = stats["counts"]
    valid = counts > 0

    if action.startswith("proto"):
        proto = torch.zeros(num_novel, feat_dim, device="cuda")
        proto[valid] = stats["proto_sum"][valid] / counts[valid].unsqueeze(1).clamp_min(1.0)
        solved = F.normalize(proto, dim=1) * base_norm
    elif action.startswith("ridge"):
        x = stats["novel_x"]
        y_idx = stats["novel_y"]
        if x.shape[0] == 0:
            raise RuntimeError("ridge action has no novel support features")
        y = torch.zeros(x.shape[0], num_novel, device=x.device)
        y.scatter_(1, y_idx.view(-1, 1), 1.0)
        if "anchor" in action and stats["base_x"].shape[0] > 0:
            bx = stats["base_x"]
            x = torch.cat([x, bx], dim=0)
            y = torch.cat([y, torch.zeros(bx.shape[0], num_novel, device=bx.device)], dim=0)
        x = F.normalize(x.float(), dim=1)
        y = y.float()
        eye = torch.eye(feat_dim, device=x.device, dtype=x.dtype)
        xtx = x.t().matmul(x)
        xty = x.t().matmul(y)
        solved = torch.linalg.solve(xtx + float(gamma) * eye, xty).t()
        solved = F.normalize(solved, dim=1) * base_norm
    else:
        raise RuntimeError(f"unknown action: {action}")

    if lambda_blend < 1.0:
        solved = F.normalize((1.0 - lambda_blend) * current + lambda_blend * solved, dim=1) * base_norm

    out = current.clone()
    out[valid] = solved[valid]
    manifest = {
        "action": action,
        "gamma": gamma,
        "lambda_blend": lambda_blend,
        "valid_count": int(valid.sum().item()),
        "num_novel": int(num_novel),
        "support_point_count": int(counts.sum().item()),
        "novel_sample_count": int(stats["novel_x"].shape[0]),
        "base_anchor_sample_count": int(stats["base_x"].shape[0]),
        "base_norm": float(base_norm.item()),
    }
    return out, manifest


def build_ahr_checkpoint(args: argparse.Namespace, ref: Ref, save_path: Path) -> tuple[Path, dict[str, object]]:
    cfg = Config.fromfile(str(ref.config))
    model = build_model(cfg.model).cuda()
    load_info = load_compatible(model, Path(cfg.backbone_weight))
    stats = collect_support_stats(
        cfg,
        model,
        args.split,
        max_novel_points=args.max_novel_points,
        max_base_points=args.max_base_points if "anchor" in args.action else 0,
    )
    weight, manifest = solve_head(model, stats, args.action, gamma=args.gamma, lambda_blend=args.lambda_blend)
    model.novel_seg_head.weight.data.copy_(weight)

    ckpt_path = save_path / "model" / f"{args.split}_model_last.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 0,
            "state_dict": model.state_dict(),
            "optimizer": {},
            "scheduler": {},
            "scaler": {},
            "best_metric_value": 0.0,
        },
        ckpt_path,
    )
    manifest["load_info"] = load_info
    manifest["checkpoint"] = str(ckpt_path)
    (save_path / "route28_ahr_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ckpt_path, manifest


def run_test(args: argparse.Namespace, ref: Ref, ckpt_path: Path, save_path: Path, out_path: Path) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY),
        "tools/test.py",
        "--config-file",
        str(ref.config),
        "--num-gpus",
        "1",
        "--options",
        f"weight={ckpt_path}",
        f"save_path={save_path}",
        "batch_size=12",
        "batch_size_val=1",
        "batch_size_test=1",
        f"num_worker={args.num_worker}",
    ]
    with out_path.open("w", encoding="utf-8", errors="ignore") as handle:
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
    text = out_path.read_text(encoding="utf-8", errors="ignore")
    if any(pattern in text for pattern in OOM_PATTERNS):
        raise RuntimeError(f"OOM detected in {out_path}")
    return int(proc.returncode)


def task_main(args: argparse.Namespace) -> int:
    start = time.time()
    ref = ref_paths(args.dataset, args.shot, args.split)
    for path in [ref.config, ref.weight, ref.test_log]:
        if not path.is_file():
            raise RuntimeError(f"missing reference artifact: {path}")
    action_id = f"{args.action}_g{str(args.gamma).replace('.', 'p')}_l{str(args.lambda_blend).replace('.', 'p')}"
    save_path = REPO / "exp" / args.dataset / (
        f"{args.dataset}_k{args.shot}_route28_ahr_{action_id}_{args.split}_{args.tag}_bs12"
    )
    save_path.mkdir(parents=True, exist_ok=True)

    reference = parse_metric(ref.test_log)
    build_start = time.time()
    ckpt_path, manifest = build_ahr_checkpoint(args, ref, save_path)
    build_seconds = time.time() - build_start
    eval_out = args.log_dir / f"{args.dataset}_k{args.shot}_{args.action}_{args.tag}.eval.out"
    rc = run_test(args, ref, ckpt_path, save_path, eval_out)
    if rc != 0:
        raise RuntimeError(f"tools/test.py exited with {rc}; see {eval_out}")
    metric = parse_metric(save_path / "test.log")
    row = {
        "tag": args.tag,
        "shot": args.shot,
        "dataset": args.dataset,
        "split": args.split,
        "action": args.action,
        "gamma": args.gamma,
        "lambda_blend": args.lambda_blend,
        "mIoU": metric["mIoU"],
        "Base": metric["Base"],
        "Novel": metric["Novel"],
        "HM": metric["HM"],
        "reference_mIoU": reference["mIoU"],
        "reference_Base": reference["Base"],
        "reference_Novel": reference["Novel"],
        "reference_HM": reference["HM"],
        "delta_HM": metric["HM"] - reference["HM"],
        "delta_Base": metric["Base"] - reference["Base"],
        "delta_Novel": metric["Novel"] - reference["Novel"],
        "build_seconds": build_seconds,
        "total_seconds": time.time() - start,
        "save_path": str(save_path),
        "eval_out": str(eval_out),
        **{f"manifest_{key}": value for key, value in manifest.items() if isinstance(value, (str, int, float))},
    }
    args.output_json.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def supervisor_main(args: argparse.Namespace) -> int:
    args.log_dir.mkdir(parents=True, exist_ok=True)
    summary = args.log_dir / f"summary_{args.tag}.txt"
    done = args.log_dir / f"done_{args.tag}.status"
    sup_log = args.log_dir / f"supervisor_{args.tag}.out"
    for path in [summary, done, sup_log]:
        if path.exists():
            path.unlink()

    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    shots = [int(item.strip()) for item in args.shots.split(",") if item.strip()]
    actions = [item.strip() for item in args.actions.split(",") if item.strip()]
    gpu_map = {"scannet200": "6", "scannetpp": "7"}
    rows: list[dict[str, object]] = []
    exit_code = 0

    try:
        for shot in shots:
            for action in actions:
                procs = []
                for dataset in datasets:
                    gpu = gpu_map.get(dataset, "6")
                    output_json = args.log_dir / f"{dataset}_k{shot}_{action}_{args.tag}.json"
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                    cmd = [
                        str(PY),
                        str(Path(__file__).resolve()),
                        "task",
                        "--tag",
                        args.tag,
                        "--log-dir",
                        str(args.log_dir),
                        "--dataset",
                        dataset,
                        "--shot",
                        str(shot),
                        "--split",
                        args.split,
                        "--action",
                        action,
                        "--gamma",
                        str(args.gamma),
                        "--lambda-blend",
                        str(args.lambda_blend),
                        "--max-novel-points",
                        str(args.max_novel_points),
                        "--max-base-points",
                        str(args.max_base_points),
                        "--num-worker",
                        str(args.num_worker),
                        "--output-json",
                        str(output_json),
                    ]
                    out_path = args.log_dir / f"{dataset}_k{shot}_{action}_{args.tag}.task.out"
                    handle = out_path.open("w", encoding="utf-8", errors="ignore")
                    log_line(sup_log, f"launch dataset={dataset} shot={shot} action={action} gpu={gpu}")
                    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
                    procs.append((proc, handle, out_path, output_json))

                for proc, handle, out_path, output_json in procs:
                    rc = proc.wait()
                    handle.close()
                    text = out_path.read_text(encoding="utf-8", errors="ignore")
                    if any(pattern in text for pattern in OOM_PATTERNS):
                        raise RuntimeError(f"OOM detected in {out_path}")
                    if rc != 0:
                        raise RuntimeError(f"task exited with {rc}: {out_path}")
                    row = json.loads(output_json.read_text(encoding="utf-8"))
                    rows.append(row)
                    log_line(
                        sup_log,
                        "done dataset={dataset} shot={shot} action={action} HM={HM:.4f} ref={reference_HM:.4f} delta={delta_HM:+.4f}".format(
                            **row
                        ),
                    )

        write_csv(args.log_dir / f"route28_ahr_p1_rows_{args.tag}.csv", rows)
        lines = [f"Route28 AHR P1 zero-BP tag={args.tag}"]
        for row in rows:
            lines.append(
                "shot={shot} dataset={dataset} action={action} HM={HM:.4f} ref={reference_HM:.4f} delta={delta_HM:+.4f} Base={Base:.4f} Novel={Novel:.4f} seconds={total_seconds:.1f}".format(
                    **row
                )
            )
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as exc:
        exit_code = 1
        log_line(sup_log, f"failed: {exc}")
        summary.write_text(f"Route28 AHR P1 failed tag={args.tag}\n{exc}\n", encoding="utf-8")
    done.write_text(str(exit_code), encoding="utf-8")
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route28 AHR P1 zero-BP support analytic head smoke.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sup = sub.add_parser("supervisor")
    sup.add_argument("--tag", required=True)
    sup.add_argument("--log-dir", type=Path, default=LOG_DIR_DEFAULT)
    sup.add_argument("--datasets", default="scannet200,scannetpp")
    sup.add_argument("--shots", default="1")
    sup.add_argument("--split", default="regis1")
    sup.add_argument("--actions", default="proto")
    sup.add_argument("--gamma", type=float, default=1.0)
    sup.add_argument("--lambda-blend", type=float, default=1.0)
    sup.add_argument("--max-novel-points", type=int, default=2048)
    sup.add_argument("--max-base-points", type=int, default=1024)
    sup.add_argument("--num-worker", type=int, default=4)

    task = sub.add_parser("task")
    task.add_argument("--tag", required=True)
    task.add_argument("--log-dir", type=Path, required=True)
    task.add_argument("--dataset", required=True, choices=("scannet200", "scannetpp"))
    task.add_argument("--shot", type=int, required=True)
    task.add_argument("--split", default="regis1")
    task.add_argument("--action", required=True, choices=("proto", "ridge", "ridge_anchor"))
    task.add_argument("--gamma", type=float, default=1.0)
    task.add_argument("--lambda-blend", type=float, default=1.0)
    task.add_argument("--max-novel-points", type=int, default=2048)
    task.add_argument("--max-base-points", type=int, default=1024)
    task.add_argument("--num-worker", type=int, default=4)
    task.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "supervisor":
        return supervisor_main(args)
    if args.cmd == "task":
        return task_main(args)
    raise RuntimeError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
