#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


TARGET = Path("/duqifei/duqifei/fewshot/HOP3D/pointcept/models/default.py")


def main() -> int:
    path = TARGET
    text = path.read_text(encoding="utf-8")
    old = '''    def _seg_logits_chunked(self, feat):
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
'''
    new = '''    def _seg_logits_chunked(self, feat):
        """Memory-equivalent streaming Phase-2 logits for dense 3D scenes."""
        N, C = feat.shape
        chunk_points = int(os.environ.get("HOP3D_FORWARD_CHUNK_POINTS", "256"))
        chunk_classes = int(os.environ.get("HOP3D_FORWARD_CHUNK_CLASSES", "16"))
        chunk_points = max(1, chunk_points)
        chunk_classes = max(1, chunk_classes)
        s1 = F.normalize(self.base_proto.to(torch.float), p=2, dim=-1)
        s2 = F.normalize(self.novel_proto.to(torch.float), p=2, dim=-1)
        logits = []
        for start in range(0, N, chunk_points):
            q = feat[start : start + chunk_points].to(torch.float)
            point_logits = []
            out_bg = q.unsqueeze(1)

            for cls_start in range(0, self.num_base, chunk_classes):
                s1c = s1[cls_start : cls_start + chunk_classes]
                proj1 = torch.matmul(q, s1c.t())
                out_fg_b = proj1.unsqueeze(2) * s1c.unsqueeze(0)
                out_bg = out_bg - out_fg_b.sum(1, keepdim=True)
                n = q.shape[0]
                point_logits.append(
                    self.classifier(out_fg_b.reshape(n * s1c.shape[0], C)).view(
                        n, s1c.shape[0]
                    )
                )

            residual = out_bg.squeeze(1)
            novel_logits = []
            bg_after_novel = out_bg
            for cls_start in range(0, self.num_novel, chunk_classes):
                s2c = s2[cls_start : cls_start + chunk_classes]
                proj2 = torch.matmul(residual, s2c.t())
                out_fg_n = proj2.unsqueeze(2) * s2c.unsqueeze(0)
                bg_after_novel = bg_after_novel - out_fg_n.sum(1, keepdim=True)
                n = q.shape[0]
                novel_logits.append(
                    self.classifier_n(out_fg_n.reshape(n * s2c.shape[0], C)).view(
                        n, s2c.shape[0]
                    )
                )

            logits.append(torch.cat(point_logits + novel_logits, dim=1))
        return torch.cat(logits, dim=0)
'''
    if old not in text:
        if "chunk_classes = int(os.environ.get(\"HOP3D_FORWARD_CHUNK_CLASSES\"" in text:
            print("streaming_logits_already_present")
            compile(text, str(path), "exec")
            return 0
        raise SystemExit("chunked block not found")
    backup = path.with_suffix(path.suffix + ".pre_streaming_20260626.bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
    print(f"patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
