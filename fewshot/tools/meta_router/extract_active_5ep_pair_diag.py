#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.data


ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "gfs-vl-rcpl-incremental-exp"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.utils.config import Config


FINAL_RE = re.compile(
    r"(?:Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"
    r"|Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/)"
)


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def resolve_config_path(dataset: str, config_path: str) -> Path:
    raw = Path(config_path)
    if raw.is_absolute() and raw.is_file():
        return raw

    repo_candidate = REPO / config_path
    if repo_candidate.is_file():
        return repo_candidate

    root_candidate = resolve_path(config_path)
    if root_candidate.is_file():
        return root_candidate

    name = config_path
    if name.endswith(".py"):
        dataset_candidate = REPO / "configs" / dataset / name
    else:
        dataset_candidate = REPO / "configs" / dataset / f"{name}.py"
    if dataset_candidate.is_file():
        return dataset_candidate

    if name.endswith(".py"):
        shared_candidate = REPO / "configs" / name
    else:
        shared_candidate = REPO / "configs" / f"{name}.py"
    if shared_candidate.is_file():
        return shared_candidate

    raise FileNotFoundError(f"Unable to resolve config '{config_path}' for dataset '{dataset}'")


def load_cfg(dataset: str, config_path: str, weight_path: str) -> Config:
    cfg = Config.fromfile(str(resolve_config_path(dataset, config_path)))
    cfg.weight = str(resolve_path(weight_path))
    return cfg


def load_model(cfg: Config, device: str) -> torch.nn.Module:
    model = build_model(cfg.model).to(device).eval()
    checkpoint = torch.load(cfg.weight, map_location="cpu")
    raw_state = checkpoint.get("state_dict", checkpoint)
    state = OrderedDict()
    for key, value in raw_state.items():
        state[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(state, strict=True)
    return model


def move_to_cuda(batch: dict, device: str) -> dict:
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    return batch


@torch.no_grad()
def infer_scene(model: torch.nn.Module, cfg: Config, data_dict: dict, device: str) -> torch.Tensor:
    pred = torch.zeros((data_dict["segment"].size, int(cfg.data.num_base_novels)), device=device)
    for fragment in data_dict["fragment_list"]:
        input_dict = collate_fn([fragment])
        input_dict = move_to_cuda(input_dict, device)
        logits = model(input_dict)["seg_logits"]
        prob = F.softmax(logits, -1)
        bs = 0
        for be in input_dict["offset"]:
            pred[input_dict["index"][bs:be], :] += prob[bs:be]
            bs = be
    return pred / pred.sum(dim=1, keepdim=True).clamp_min(1e-12)


def entropy(prob: torch.Tensor) -> torch.Tensor:
    return -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=1)


def pair_metrics(ref: torch.Tensor, cand: torch.Tensor, num_bases: int) -> dict[str, float]:
    ref = ref.float()
    cand = cand.float()
    ref_top_val, ref_top = ref.max(dim=1)
    cand_top_val, cand_top = cand.max(dim=1)
    ref_is_base = ref_top < num_bases
    cand_is_base = cand_top < num_bases
    changed = ref_top != cand_top
    high_conf_base = ref_is_base & (ref_top_val >= 0.70)
    high_conf_base_flip = high_conf_base & (~cand_is_base)
    ref_top2 = torch.topk(ref, k=2, dim=1).values
    cand_top2 = torch.topk(cand, k=2, dim=1).values
    ref_novel = ref[:, num_bases:]
    cand_novel = cand[:, num_bases:]
    base_to_novel = ref_is_base & (~cand_is_base)
    novel_to_base = (~ref_is_base) & cand_is_base
    low_margin = (ref_top2[:, 0] - ref_top2[:, 1]) <= 0.20

    return {
        "n": float(ref.shape[0]),
        "ref_base_win_ratio": ref_is_base.float().mean().item(),
        "cand_base_win_ratio": cand_is_base.float().mean().item(),
        "delta_base_win_ratio": cand_is_base.float().mean().item() - ref_is_base.float().mean().item(),
        "ref_novel_mass": ref_novel.sum(dim=1).mean().item(),
        "cand_novel_mass": cand_novel.sum(dim=1).mean().item(),
        "delta_novel_mass": cand_novel.sum(dim=1).mean().item() - ref_novel.sum(dim=1).mean().item(),
        "ref_entropy": entropy(ref).mean().item(),
        "cand_entropy": entropy(cand).mean().item(),
        "delta_entropy": entropy(cand).mean().item() - entropy(ref).mean().item(),
        "ref_abs_margin": (ref_top2[:, 0] - ref_top2[:, 1]).mean().item(),
        "cand_abs_margin": (cand_top2[:, 0] - cand_top2[:, 1]).mean().item(),
        "delta_abs_margin": (cand_top2[:, 0] - cand_top2[:, 1]).mean().item() - (ref_top2[:, 0] - ref_top2[:, 1]).mean().item(),
        "disagreement_ratio": changed.float().mean().item(),
        "base_to_novel_ratio": base_to_novel.float().mean().item(),
        "novel_to_base_ratio": novel_to_base.float().mean().item(),
        "high_conf_base_total_ratio": high_conf_base.float().mean().item(),
        "high_conf_base_flip_total_ratio": high_conf_base_flip.float().mean().item(),
        "low_margin_total_ratio": low_margin.float().mean().item(),
        "low_margin_change_total_ratio": (low_margin & changed).float().mean().item(),
        "low_margin_base_to_novel_ratio": (low_margin & base_to_novel).float().mean().item(),
        "high_conf_base_flip_ratio": high_conf_base_flip.float().sum().item() / max(1.0, high_conf_base.float().sum().item()),
    }


def parse_metric_from_log(path: str | None) -> dict[str, float]:
    if not path:
        return {}
    p = resolve_path(path)
    if not p.is_file():
        return {}
    text = p.read_text(encoding="utf-8", errors="ignore")
    matches = FINAL_RE.findall(text)
    if not matches:
        return {}
    last = matches[-1]
    if last[0]:
        miou, base, novel, hm = (float(x) for x in last[:4])
    else:
        miou, base, novel, hm = (float(x) for x in last[4:8])
    return {
        "mIoU": miou,
        "Base": base,
        "Novel": novel,
        "HM": hm,
    }


def run_diag(args: argparse.Namespace) -> dict[str, object]:
    device = args.device
    ref_cfg = load_cfg(args.dataset, args.reference_config, args.reference_weight)
    cand_cfg = load_cfg(args.dataset, args.candidate_config, args.candidate_weight)

    loader = torch.utils.data.DataLoader(
        build_dataset(ref_cfg.data.test),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda batch: batch,
    )

    ref_model = load_model(ref_cfg, device)
    cand_model = load_model(cand_cfg, device)

    sums: dict[str, float] = {}
    total_points = 0.0
    scene_count = 0
    for idx, batch in enumerate(loader):
        if args.max_val_batches > 0 and idx >= args.max_val_batches:
            break
        ref_prob = infer_scene(ref_model, ref_cfg, batch[0], device)
        cand_prob = infer_scene(cand_model, cand_cfg, batch[0], device)
        metrics = pair_metrics(ref_prob, cand_prob, int(ref_cfg.data.num_bases))
        weight_n = metrics.pop("n")
        total_points += weight_n
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value * weight_n
        scene_count += 1
        del ref_prob, cand_prob
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    del ref_model, cand_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    out: dict[str, object] = {
        "candidate_id": args.candidate_id,
        "dataset": args.dataset,
        "split": args.split,
        "scene_count": scene_count,
        "sampled_points": int(total_points),
        "max_val_batches": args.max_val_batches,
    }
    if total_points > 0:
        for key, value in sums.items():
            out[key] = value / total_points

    cand_metric = parse_metric_from_log(args.candidate_log)
    ref_metric = parse_metric_from_log(args.reference_log)
    if cand_metric:
        out["candidate_mIoU_5ep"] = cand_metric.get("mIoU")
        out["candidate_Base_5ep"] = cand_metric.get("Base")
        out["candidate_Novel_5ep"] = cand_metric.get("Novel")
        out["candidate_HM_5ep"] = cand_metric.get("HM")
    if ref_metric:
        out["reference_mIoU_5ep"] = ref_metric.get("mIoU")
        out["reference_Base_5ep"] = ref_metric.get("Base")
        out["reference_Novel_5ep"] = ref_metric.get("Novel")
        out["reference_HM_5ep"] = ref_metric.get("HM")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--candidate-config", required=True)
    parser.add_argument("--candidate-weight", required=True)
    parser.add_argument("--candidate-log", default="")
    parser.add_argument("--reference-config", required=True)
    parser.add_argument("--reference-weight", required=True)
    parser.add_argument("--reference-log", default="")
    parser.add_argument("--max-val-batches", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = run_diag(args)
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
