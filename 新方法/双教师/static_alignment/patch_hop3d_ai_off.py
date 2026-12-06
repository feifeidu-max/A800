import io

path = "/duqifei/duqifei/fewshot/HOP3D/pointcept/engines/train.py"
src = open(path, encoding="utf-8").read()

# 1) AI-off gate: wrap the AI merge so that when enable_ai=False the PS-only
#    prediction (with -1 regions left unfilled) is used.
old = """            new_predictions.append(refined_labels)

        # Merge predictions from all batches and update background regions only
        prediction = torch.cat(new_predictions, dim=0)"""
new = """            new_predictions.append(refined_labels)

        # Merge predictions from all batches (AI enabled only when enable_ai=True)
        if getattr(self.cfg, "enable_ai", True):
            prediction = torch.cat(new_predictions, dim=0)"""
assert old in src, "AI merge pattern not found"
src = src.replace(old, new, 1)

# 2) pseudo_label_mask: in AI-off, VLM-filled pseudo labels are still the PS points
old2 = """        # ========== Build pseudo-label mask (for conditional entropy) ==========
        # Mark points that are VLM-filled pseudo labels (originally background -1 but filled)
        pseudo_label_mask = bg_label_mask & (prediction != -1)"""
new2 = """        # ========== Build pseudo-label mask (for conditional entropy) ==========
        # Mark points that are VLM-filled pseudo labels (originally background -1 but filled)
        pseudo_label_mask = bg_label_mask & (prediction != -1)"""
assert old2 in src, "pseudo_label_mask pattern not found"

open(path, "w", encoding="utf-8").write(src)
print("HOP3D trainer patched (enable_ai gate).")
# verify
src2 = open(path, encoding="utf-8").read()
assert 'getattr(self.cfg, "enable_ai", True)' in src2
print("verify OK")