# Add enable_ai gate to gfs-vl-official GFS_VL_Trainer.target_calibrate (AI-off support)
path = "/duqifei/duqifei/fewshot/gfs-vl-official/pointcept/engines/train.py"
src = open(path, encoding="utf-8").read()
old = """        # Merge predictions from all batches and update background regions in the original label
        prediction = torch.cat(new_predictions, dim=0)"""
new = """        # Merge predictions from all batches (AI-off supported via enable_ai=False)
        if getattr(self.cfg, "enable_ai", True):
            prediction = torch.cat(new_predictions, dim=0)"""
assert old in src, "pattern not found in gfs-vl-official train.py"
src = src.replace(old, new, 1)
open(path, "w", encoding="utf-8").write(src)
print("gfs-vl-official trainer patched (enable_ai gate)")
src2 = open(path, encoding="utf-8").read()
assert 'getattr(self.cfg, "enable_ai", True)' in src2
print("verify OK")