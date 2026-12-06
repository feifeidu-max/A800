#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


TARGET = Path("/duqifei/duqifei/fewshot/HOP3D/pointcept/models/default.py")


def main() -> int:
    path = TARGET
    text = path.read_text(encoding="utf-8")
    if "import os\n" not in text.splitlines()[:8]:
        text = text.replace("import torch\n", "import os\nimport torch\n", 1)

    old = '''    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        
        if isinstance(point, Point):
            feat = point.feat  # [N, C]
        else:
            feat = point
        
        N, C = feat.shape
        
        # ========== Orthogonal decomposition + MLP classification (match the paper) ==========
        # 1) Decompose into base/novel subspaces
        out_fg_b, out_fg_n, out_bg = self.orthogonal_decompose(
            feat, self.base_proto, self.novel_proto
        )  # [N, K_b, C], [N, K_n, C], [N, 1, C]
        
        # 2) Base classification: apply MLP to each base-projection component
        out_fg_b_flat = out_fg_b.reshape(N * self.num_base, C)  # [N*K_b, C]
        preds_base = self.classifier(out_fg_b_flat).view(N, self.num_base)  # [N, K_b]
        
        # 3) Novel classification: apply MLP to background + novel-projection components
        feats_n = torch.cat([out_bg, out_fg_n], dim=1)  # [N, 1+K_n, C]
        feats_n_flat = feats_n.reshape(N * (1 + self.num_novel), C)  # [N*(1+K_n), C]
        preds_novel = self.classifier_n(feats_n_flat).view(N, 1 + self.num_novel)  # [N, 1+K_n]
        
        # 4) Concatenate outputs: [base_1, ..., base_Kb, novel_1, ..., novel_Kn]
        # Note: 3D point cloud segmentation does not require an explicit background class.
        seg_logits = torch.cat([
            preds_base,            # base classes
            preds_novel[:, 1:]     # novel classes (drop background)
        ], dim=1)  # [N, K_b+K_n]
        
        # ========== Prototype similarity matrix (for orthogonality loss) ==========
        if self.training:
            # Normalize prototypes
            novel_norm = F.normalize(self.novel_proto, p=2, dim=-1)  # [K_n, C]
            base_norm = F.normalize(self.base_proto, p=2, dim=-1)  # [K_b, C]
            all_proto = torch.cat([novel_norm, base_norm], dim=0)  # [K_n+K_b, C]
            # Similarity matrix between novel prototypes and all prototypes
            proto_sim = torch.matmul(novel_norm, all_proto.t())  # [K_n, K_n+K_b]
            
            return dict(seg_logits=seg_logits, proto_sim=proto_sim)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)
'''
    new = '''    def _seg_logits_chunked(self, feat):
        """Memory-equivalent chunked Phase-2 logits for dense 3D scenes."""
        N, C = feat.shape
        chunk_points = int(os.environ.get("HOP3D_FORWARD_CHUNK_POINTS", "4096"))
        chunk_points = max(1, chunk_points)
        s1 = F.normalize(self.base_proto.to(torch.float), p=2, dim=-1)
        s2 = F.normalize(self.novel_proto.to(torch.float), p=2, dim=-1)
        logits = []
        for start in range(0, N, chunk_points):
            q = feat[start : start + chunk_points].to(torch.float)
            n = q.shape[0]

            proj1 = torch.matmul(q, s1.t())
            out_fg_b = proj1.unsqueeze(2) * s1.unsqueeze(0)
            out_bg = q.unsqueeze(1) - out_fg_b.sum(1, keepdim=True)

            preds_base = self.classifier(out_fg_b.reshape(n * self.num_base, C)).view(
                n, self.num_base
            )

            proj2 = torch.matmul(out_bg.squeeze(1), s2.t())
            out_fg_n = proj2.unsqueeze(2) * s2.unsqueeze(0)
            out_bg = out_bg - out_fg_n.sum(1, keepdim=True)
            feats_n = torch.cat([out_bg, out_fg_n], dim=1)
            preds_novel = self.classifier_n(
                feats_n.reshape(n * (1 + self.num_novel), C)
            ).view(n, 1 + self.num_novel)

            logits.append(torch.cat([preds_base, preds_novel[:, 1:]], dim=1))
        return torch.cat(logits, dim=0)

    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        
        if isinstance(point, Point):
            feat = point.feat  # [N, C]
        else:
            feat = point
        
        seg_logits = self._seg_logits_chunked(feat)
        
        # ========== Prototype similarity matrix (for orthogonality loss) ==========
        if self.training:
            # Normalize prototypes
            novel_norm = F.normalize(self.novel_proto, p=2, dim=-1)  # [K_n, C]
            base_norm = F.normalize(self.base_proto, p=2, dim=-1)  # [K_b, C]
            all_proto = torch.cat([novel_norm, base_norm], dim=0)  # [K_n+K_b, C]
            # Similarity matrix between novel prototypes and all prototypes
            proto_sim = torch.matmul(novel_norm, all_proto.t())  # [K_n, K_n+K_b]
            
            return dict(seg_logits=seg_logits, proto_sim=proto_sim)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)
'''
    if new in text:
        print("chunked_forward_already_present")
    elif old in text:
        backup = path.with_suffix(path.suffix + ".pre_chunked_20260626.bak")
        if not backup.exists():
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        text = text.replace(old, new, 1)
        path.write_text(text, encoding="utf-8")
        print(f"patched {path}")
    else:
        raise SystemExit("target forward block not found")

    compile(path.read_text(encoding="utf-8"), str(path), "exec")
    print("syntax_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
