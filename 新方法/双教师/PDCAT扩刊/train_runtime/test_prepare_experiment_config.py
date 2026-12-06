"""Check paired-config construction without loading a model or data labels."""

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
SPEC = importlib.util.spec_from_file_location("prepare_experiment_config", Path(__file__).with_name("prepare_experiment_config.py"))
CFG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CFG)


def original(novel):
    return {"epoch": 80, "eval_epoch": 80,
            "model": {"num_base_classes": 12, "num_novel_classes": novel},
            "optimizer": {"type": "Adam", "lr": 0.001},
            "scheduler": {"type": "OneCycleLR", "pct_start": 0.05},
            "hooks": [{"type": "BackboneLoader"}, {"type": "GFS_MultiregTrain_PreciseEvaluator"}],
            "data": {"train": {"transform": [{"type": "Collect", "keys": ("coord", "segment", "anchor_teacher")}]},
                     "regis1": {"transform": []}, "regis2": {"transform": [{"type": "ToTensor"}]},
                     "val": {"type": "must_not_build"}}}


class ConfigTests(unittest.TestCase):
    def build(self, dataset="sc200", shot=1, variant="C", n=1201, **changes):
        classes = list(range(57 if dataset == "sc200" else 30))
        values = dict(adapter_root="/budget", dataset=dataset,
                      registration=f"{dataset}_k{shot}_r2", shot=shot, fold=2,
                      anchor_bank="/bank", instance_dir="/instances", n_train=n,
                      class_names=classes, base_names=classes[:12], class_weights=[1.0] * len(classes),
                      phase1="/initial/model_best.pth", vlm="/frozen/teacher.pth",
                      save_path="/new_run", variant=variant, pilot_epochs=8)
        source = changes.pop("_original", original(len(classes) - 12))
        values.update(changes)
        return CFG.transform_config(source, **values)

    def test_all_four_use_eight_epoch_prefix_and_eighty_epoch_lr(self):
        for ds, n, updates in (("sc200", 1201, 1200), ("scpp", 712, 712)):
            for shot in (1, 5):
                cfg = self.build(ds, shot, n=n)
                self.assertEqual((cfg["epoch"], cfg["eval_epoch"]), (80, 80))
                self.assertEqual(cfg["pilot_optimizer_steps"], updates)
                self.assertEqual((cfg["batch_size"], cfg["dual_teacher_accum_steps"]), (2, 4))
                self.assertIsNone(cfg["data"]["val"])
                self.assertFalse(cfg["evaluate"])

    def test_a_b_only_change_explicit_candidate_switches(self):
        c = self.build()
        b = self.build(variant="B")
        self.assertEqual(c["data"], b["data"])
        self.assertEqual(c["model"], b["model"])
        self.assertEqual(c["optimizer"], b["optimizer"])
        self.assertEqual(c["class_weight"], b["class_weight"])
        self.assertFalse(c["pdcat_enable_a"])
        self.assertFalse(c["pdcat_enable_b"])
        self.assertTrue(b["pdcat_enable_b"])
        with self.assertRaisesRegex(ValueError, "fitted training-only"):
            self.build(variant="AB")
        ab = self.build(variant="AB", reliability_json="/fitted/model.json")
        self.assertTrue(ab["pdcat_enable_a"] and ab["pdcat_enable_b"])

    def test_identity_and_partial_accumulation_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "registration/data/shot/fold"):
            self.build(registration="scpp_k1_r2")
        with self.assertRaisesRegex(ValueError, "partial accumulation"):
            self.build(n=599)
        with self.assertRaisesRegex(ValueError, "invalid pilot"):
            self.build(pilot_epochs=81)

    def test_no_legacy_noise_list_or_validation_hooks(self):
        cfg = self.build()
        self.assertIsNone(cfg["noise_class_ids"])
        self.assertEqual(cfg["hooks"], [{"type": "BackboneLoader"}])
        self.assertNotIn("anchor_teacher", cfg["data"]["train"]["transform"][0]["keys"])
        self.assertIn("normal", cfg["data"]["train"]["transform"][0]["keys"])
        self.assertIsNone(cfg["data"]["train"]["epoch"])
        self.assertEqual(cfg["custom_imports"]["imports"], ["pointcept.datasets.strict_datasets", "pdcat_trainer"])
        self.assertTrue(cfg["data"]["train"]["require_bank"])
        self.assertNotIn("regis1", cfg["data"])

    def test_original_model_optimizer_and_source_are_preserved(self):
        src = original(45)
        before = copy.deepcopy(src)
        self.build(_original=src)
        self.assertEqual(src, before)
        c = self.build()
        self.assertEqual(c["model"], src["model"])
        self.assertEqual(c["optimizer"], src["optimizer"])

    def test_static_weights_are_bound_to_bank_and_base_is_one(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "scene.npz"
            np.savez(path, segment=np.array([-1, 12, 12, 13, 56], dtype=np.int16))
            manifest = {"records": {"scene": {"path": path.name, "sha256": CFG.digest(path)}}}
            weights, counts = CFG.static_class_weights(root, manifest, 57)
            self.assertEqual(weights[:12], [1.0] * 12)
            self.assertEqual((counts[12], counts[13], counts[56]), (2, 1, 1))
            self.assertTrue(all(0.5 <= x <= 3.0 for x in weights[12:]))
            with path.open("ab") as fp:
                fp.write(b"changed")
            with self.assertRaisesRegex(ValueError, "bank changed"):
                CFG.static_class_weights(root, manifest, 57)

    def test_config_parser_does_not_execute_imports_or_calls(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cfg.py"
            path.write_text("model=dict(a=1)\ndata=dict()\noptimizer=dict()\nscheduler=dict()\n", encoding="utf-8")
            self.assertEqual(CFG.load_original(path)["model"], {"a": 1})
            path.write_text("import os\nmodel=dict()\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "resolved assignments"):
                CFG.load_original(path)
            path.write_text("model=__import__('os')\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "executable or unsupported"):
                CFG.load_original(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
