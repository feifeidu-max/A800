#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Insert Trusted Propagation Gate (TPG) into novel_adapter_v3u_fusion_trainer.py

Three edits, each oldText must be unique. No-op safe: exits non-zero without
writing if any anchor is missing/ambiguous.
"""
import sys

PATH = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/pointcept/engines/novel_adapter_v3u_fusion_trainer.py"

with open(PATH, "r", encoding="utf-8") as f:
    src = f.read()

edits = []

# ---- Edit 1: apply the gate on both deltas before building adapted_logits ----
old1 = """        if not residual_enable:
            model_novel_delta = torch.zeros_like(model_novel_delta)
        if proposal_enable:
            model_boundary_delta = (
                model_boundary_delta * proposal_gate[:, None].float()
            )
        else:
            model_boundary_delta = torch.zeros_like(model_boundary_delta)
        adapted_logits = original_logits + model_novel_delta + model_boundary_delta"""
new1 = """        if not residual_enable:
            model_novel_delta = torch.zeros_like(model_novel_delta)
        if proposal_enable:
            model_boundary_delta = (
                model_boundary_delta * proposal_gate[:, None].float()
            )
        else:
            model_boundary_delta = torch.zeros_like(model_boundary_delta)
        if bool(
            getattr(self.cfg, "adapter_fusion_trusted_gate_enable", False)
        ):
            trusted_gate = self._compute_trusted_gate(
                original_logits, model_novel_delta, model_boundary_delta, output
            )
            model_novel_delta = (
                model_novel_delta * trusted_gate[:, None].float()
            )
            model_boundary_delta = (
                model_boundary_delta * trusted_gate[:, None].float()
            )
        adapted_logits = original_logits + model_novel_delta + model_boundary_delta"""
edits.append((old1, new1, "edit1_gate_apply"))

# ---- Edit 2: insert the _compute_trusted_gate helper before target_calibrate ----
old2 = """        ret_dict["seg_scores"] = original_logits
        ret_dict["seg_preds"] = original_prediction

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):"""
new2 = """        ret_dict["seg_scores"] = original_logits
        ret_dict["seg_preds"] = original_prediction

    @torch.no_grad()
    def _compute_trusted_gate(
        self, original_logits, model_novel_delta, model_boundary_delta, output
    ):
        \"\"\"Trusted Propagation Gate.

        A point whose prediction the Adapter changed is allowed to keep the
        adapted answer (and therefore to be propagated by the original AI)
        only when its frozen, support-independent evidence is strong enough.
        Rejected points have their delta zeroed, i.e. adapted logits equal the
        original VLM logits bit-for-bit and PS/AI/AI-propagation behave as the
        untouched v3U flow.  Evidence comes exclusively from the frozen UCGRA
        forward outputs; no GT / origin_segment / PS-AI / training history is
        read here.
        \"\"\"
        cfg = self.cfg
        tau_agree = float(
            getattr(cfg, "adapter_fusion_trusted_gate_agree", 0.75)
        )
        tau_reliab = float(
            getattr(cfg, "adapter_fusion_trusted_gate_reliab", 0.0)
        )
        tau_margin = float(
            getattr(cfg, "adapter_fusion_trusted_gate_margin", 0.0)
        )
        tau_base = float(
            getattr(cfg, "adapter_fusion_trusted_gate_base_pvalue", 0.10)
        )
        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        pre_gate_logits = (
            original_logits + model_novel_delta + model_boundary_delta
        )
        pre_gate_total = pre_gate_logits[:, :num_total]
        pre_gate_topv, _ = pre_gate_total.topk(k=2, dim=1)
        pre_gate_pred = pre_gate_total.argmax(dim=1)
        pre_gate_margin = pre_gate_topv[:, 0] - pre_gate_topv[:, 1]
        original_raw_prediction = original_logits[:, :num_total].argmax(dim=1)
        changed = pre_gate_pred != original_raw_prediction
        is_base_to_novel = (original_raw_prediction < num_base) & (
            pre_gate_pred >= num_base
        )
        local_agree = output.get("local_candidate_agreement")
        self_reliab = output.get("self_support_reliability")
        base_pvalue = output.get("base_conformal_pvalue")
        trusted = torch.ones_like(changed)
        if local_agree is not None:
            trusted &= local_agree.float() >= tau_agree
        if self_reliab is not None:
            trusted &= self_reliab.float() >= tau_reliab
        if tau_margin > 0.0:
            trusted &= pre_gate_margin >= tau_margin
        if base_pvalue is not None:
            trusted &= (~is_base_to_novel) | (base_pvalue.float() <= tau_base)
        trusted_gate = (~changed) | trusted
        stats = self.fusion_step_stats
        stats.setdefault("trusted_gate_points", 0)
        stats.setdefault("trusted_gate_accepted_points", 0)
        stats.setdefault("trusted_gate_rejected_points", 0)
        stats["trusted_gate_points"] += int(changed.sum().item())
        stats["trusted_gate_accepted_points"] += int(
            (changed & trusted).sum().item()
        )
        stats["trusted_gate_rejected_points"] += int(
            (changed & ~trusted).sum().item()
        )
        return trusted_gate

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):"""
edits.append((old2, new2, "edit2_helper"))

# ---- Edit 3: declare TPG counters in __init__ fusion_step_stats ----
old3 = """            "target_pair_bridge_candidate_count_hist": {
                "0": 0,
                "1": 0,
                "2": 0,
                "3": 0,
                "gt3": 0,
            },
        }"""
new3 = """            "target_pair_bridge_candidate_count_hist": {
                "0": 0,
                "1": 0,
                "2": 0,
                "3": 0,
                "gt3": 0,
            },
            "trusted_gate_points": 0,
            "trusted_gate_accepted_points": 0,
            "trusted_gate_rejected_points": 0,
        }"""
edits.append((old3, new3, "edit3_stats"))

for old, new, name in edits:
    count = src.count(old)
    if count != 1:
        print(f"FAIL {name}: anchor count={count} (expected 1)", file=sys.stderr)
        sys.exit(1)

for old, new, name in edits:
    src = src.replace(old, new, 1)
    print(f"OK {name}")

with open(PATH, "w", encoding="utf-8") as f:
    f.write(src)
print("written", PATH)
