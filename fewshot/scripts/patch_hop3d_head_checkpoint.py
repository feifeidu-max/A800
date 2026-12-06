#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


TARGET = Path("/duqifei/duqifei/fewshot/HOP3D/pointcept/models/default.py")


def main() -> int:
    path = TARGET
    text = path.read_text(encoding="utf-8")
    if "import os\n" not in text.splitlines()[:10]:
        text = text.replace("import torch\n", "import os\nimport torch\n", 1)
    if "from torch.utils.checkpoint import checkpoint\n" not in text:
        text = text.replace("import torch.nn.functional as F\n", "import torch.nn.functional as F\nfrom torch.utils.checkpoint import checkpoint\n", 1)

    old = '''        # 2) Base classification: apply MLP to each base-projection component
        out_fg_b_flat = out_fg_b.reshape(N * self.num_base, C)  # [N*K_b, C]
        preds_base = self.classifier(out_fg_b_flat).view(N, self.num_base)  # [N, K_b]
        
        # 3) Novel classification: apply MLP to background + novel-projection components
        feats_n = torch.cat([out_bg, out_fg_n], dim=1)  # [N, 1+K_n, C]
        feats_n_flat = feats_n.reshape(N * (1 + self.num_novel), C)  # [N*(1+K_n), C]
        preds_novel = self.classifier_n(feats_n_flat).view(N, 1 + self.num_novel)  # [N, 1+K_n]
'''
    new = '''        # 2) Base classification: apply MLP to each base-projection component.
        # Gradient checkpointing keeps the paper-equivalent head while reducing
        # peak memory on dense 3D scenes.
        out_fg_b_flat = out_fg_b.reshape(N * self.num_base, C)  # [N*K_b, C]
        if self.training:
            preds_base_flat = checkpoint(self.classifier, out_fg_b_flat, use_reentrant=False)
        else:
            preds_base_flat = self.classifier(out_fg_b_flat)
        preds_base = preds_base_flat.view(N, self.num_base)  # [N, K_b]
        
        # 3) Novel classification: same MLP, streamed over novel classes to avoid
        # materializing a single huge [N*(1+K_n), C] activation block.
        chunk_classes = int(os.environ.get("HOP3D_HEAD_CHUNK_CLASSES", "8"))
        chunk_classes = max(1, chunk_classes)
        if self.training:
            bg_pred = checkpoint(
                self.classifier_n, out_bg.reshape(N, C), use_reentrant=False
            ).view(N, 1)
        else:
            bg_pred = self.classifier_n(out_bg.reshape(N, C)).view(N, 1)
        novel_pred_chunks = []
        for cls_start in range(0, self.num_novel, chunk_classes):
            chunk = out_fg_n[:, cls_start : cls_start + chunk_classes, :].contiguous()
            chunk_size = chunk.shape[1]
            chunk_flat = chunk.reshape(N * chunk_size, C)
            if self.training:
                pred_flat = checkpoint(self.classifier_n, chunk_flat, use_reentrant=False)
            else:
                pred_flat = self.classifier_n(chunk_flat)
            novel_pred_chunks.append(pred_flat.view(N, chunk_size))
        preds_novel = torch.cat([bg_pred] + novel_pred_chunks, dim=1)  # [N, 1+K_n]
'''
    if old not in text:
        if "HOP3D_HEAD_CHUNK_CLASSES" in text and "preds_base_flat = checkpoint" in text:
            print("head_checkpoint_already_present")
            compile(text, str(path), "exec")
            return 0
        raise SystemExit("target base/novel classifier block not found")

    backup = path.with_suffix(path.suffix + ".pre_head_checkpoint_20260626.bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
    print(f"patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
