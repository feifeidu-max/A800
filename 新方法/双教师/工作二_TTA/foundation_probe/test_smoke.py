#!/usr/bin/env python3
"""Smoke runner unit checks: no torch, official package, GPU, or real checkpoint."""
import ast
import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("smoke_runner", Path(__file__).with_name("smoke_sonata.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def argv(root, out):
    return ["--source-dir", str(root/"source"), "--weight", str(root/"weights/model.pth"),
            "--config", str(root/"config/config.json"), "--dev-dir", str(root/"dev"), "--out-dir", str(out)]


def config_fixture():
    checkpoint = dict(in_channels=9, enc_channels=(48,96,192,384,512), enc_mode=True, drop_path=.3,
                      enable_flash=True, attn_drop=0.0, order=("z", "z-trans", "hilbert", "hilbert-trans"))
    public = dict(in_channels=9, enc_channels=[48,96,192,384,512], enc_mode=True, drop_path=.3,
                  enable_flash=True, attn_drop=0.0, order=["z", "z-trans", "hilbert", "hilbert-trans"],
                  dec_channels=[96,96,192,384], dec_depths=[3,3,3,3], dec_num_head=[6,6,12,32],
                  dec_patch_size=[1024]*5, freeze_encoder=False, layer_scale=None)
    return checkpoint, public


class SmokeTests(unittest.TestCase):
    def test_no_torch_official_import_and_python38_syntax(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("sonata", sys.modules)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key], "4")
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        code = Path(p.__file__).read_text(encoding="utf-8")
        ast.parse(code, feature_version=(3, 8))
        tree = ast.parse(code)
        module_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        imported = [alias.name for n in module_imports if isinstance(n, ast.Import) for alias in n.names]
        imported += [n.module for n in module_imports if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(name in ("torch", "sonata") for name in imported))
        self.assertNotIn("sonata.load(", code)
        self.assertNotIn("from_pretrained(", code)
        self.assertEqual(p.N_POINTS, 237895)
        self.assertEqual(p.SCENE, "scene0392_00")

    def test_geometry_whitelist_color_range_and_no_mutation(self):
        data = {key:np.ones((4, 3), dtype=np.float32) for key in ("coord", "color", "normal")}
        original = {key:v.copy() for key,v in data.items()}
        p.check_geometry(data, 4)
        for key in data:
            np.testing.assert_array_equal(data[key], original[key])
        with self.assertRaisesRegex(ValueError, "whitelist"):
            p.check_geometry(dict(data, segment=np.zeros(4)), 4)
        bad = copy.deepcopy(data); bad["color"][0, 0] = 256
        with self.assertRaisesRegex(ValueError, "RGB"):
            p.check_geometry(bad, 4)
        bad = copy.deepcopy(data); bad["normal"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "normal"):
            p.check_geometry(bad, 4)

    def test_all_original_inverse_mapping_and_collision_detection(self):
        # Two points per grid cell after official bbox center shift at 2cm.
        coord = np.array([[0, 0, 0], [.001, 0, 0], [.06, 0, 0], [.061, 0, 0]], dtype=np.float32)
        representative = np.array([0, 2], dtype=np.int64)
        inverse = np.array([0, 0, 1, 1], dtype=np.int64)
        shifted = coord.copy(); lo, hi = shifted.min(0), shifted.max(0)
        shifted -= [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]]
        grid = np.floor(shifted/np.array(.02)).astype(np.int64); grid -= grid.min(0)
        result = p.check_inverse(coord, representative, grid[representative], inverse)
        self.assertEqual(result["original_rows_covered"], 4)
        self.assertEqual(result["grid_points"], 2)
        self.assertEqual(result["max_points_per_grid"], 2)
        with self.assertRaisesRegex(ValueError, "missing/out of range"):
            p.check_inverse(coord, representative, grid[representative], np.array([0, 0, 1, 2]))
        with self.assertRaisesRegex(ValueError, "disagreement"):
            p.check_inverse(coord, representative[::-1], grid[representative], inverse)
        altered = grid[representative].copy(); altered[1, 2] = 3
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            p.check_inverse(coord, representative, altered, inverse)
        feat = np.arange(2*1088, dtype=np.float32).reshape(2, 1088)
        recovered = feat[inverse]
        self.assertEqual(recovered.shape, (4, 1088))
        np.testing.assert_array_equal(recovered[representative], feat)

    def test_hierarchy_channels_and_frozen_buffers(self):
        for stage, channels in enumerate(((512, 384), (896, 192), (1088, 96), (1088, 48))):
            p.check_hierarchy_channels(stage, *channels)
        with self.assertRaisesRegex(ValueError, "channel mismatch"):
            p.check_hierarchy_channels(1, 512, 192)
        before = dict(sha256="params_and_buffers", BN_buffers={"running_mean": [0., 1.]})
        p.check_model_unchanged(before, copy.deepcopy(before))
        after = copy.deepcopy(before); after["BN_buffers"]["running_mean"][0] = .1
        with self.assertRaisesRegex(ValueError, "BN state changed"):
            p.check_model_unchanged(before, after)

    def test_weights_only_exact_config_and_tensor_schema_no_fallback(self):
        actual, config = config_fixture()
        checkpoint = dict(config=actual, state_dict={"weight":np.ones(3)})
        torch = mock.Mock(Tensor=np.ndarray)
        torch.load.return_value = checkpoint
        self.assertIs(p.safe_checkpoint(torch, Path("verified.pth"), config), checkpoint)
        torch.load.assert_called_once_with("verified.pth", map_location="cpu", weights_only=True)
        torch.load.reset_mock()
        torch.load.side_effect = RuntimeError("restricted unpickler refusal")
        with self.assertRaisesRegex(RuntimeError, "refusal"):
            p.safe_checkpoint(torch, Path("verified.pth"), config)
        self.assertEqual(torch.load.call_count, 1)
        torch.load.side_effect = None
        torch.load.return_value = dict(config=dict(in_channels=6), state_dict={"weight":np.ones(3)})
        with self.assertRaisesRegex(ValueError, "config differs"):
            p.safe_checkpoint(torch, Path("verified.pth"), config)
        torch.load.return_value = dict(config=actual, state_dict={"weight":"not a tensor"})
        with self.assertRaisesRegex(ValueError, "named tensors"):
            p.safe_checkpoint(torch, Path("verified.pth"), config)

    def test_config_exact_extras_defaults_and_no_checkpoint_mutation(self):
        actual, public = config_fixture(); original = copy.deepcopy(actual)
        result = p.config_contract(actual, public)
        self.assertEqual(actual, original)
        self.assertIs(type(actual["enc_channels"]), tuple)
        self.assertFalse("freeze_encoder" in actual or "dec_channels" in actual)
        self.assertEqual(result["checkpoint_only_keys"], [])
        self.assertEqual(len(result["public_only_keys"]), 6)
        self.assertIs(result["effective_encoder_config"]["freeze_encoder"], False)
        self.assertIsNone(result["effective_encoder_config"]["layer_scale"])
        self.assertEqual(len(result["unused_decoder"]["public_values"]["dec_patch_size"]), 5)
        self.assertEqual(len(result["unused_decoder"]["constructor_defaults"]["dec_patch_size"]), 4)
        self.assertTrue(result["constructor_uses_checkpoint_config_unmodified"])

    def test_config_unknown_extra_missing_extra_or_changed_extra_rejected(self):
        actual, public = config_fixture()
        variants = []
        changed = copy.deepcopy(public); changed["unknown"] = 1; variants.append((actual, changed))
        changed = copy.deepcopy(actual); changed["unknown"] = 1; variants.append((changed, public))
        changed = copy.deepcopy(public); del changed["layer_scale"]; variants.append((actual, changed))
        changed = copy.deepcopy(public); changed["dec_patch_size"] = [1024]*4; variants.append((actual, changed))
        changed = copy.deepcopy(public); changed["freeze_encoder"] = 0; variants.append((actual, changed))
        for a, b in variants:
            with self.subTest(actual_keys=list(a), public_keys=list(b)):
                with self.assertRaisesRegex(ValueError, "config differs"):
                    p.config_contract(a, b)

    def test_config_shared_value_mode_and_scalar_types_rejected(self):
        actual, public = config_fixture()
        for key, value in (("in_channels", 6), ("in_channels", 9.0), ("enable_flash", 1),
                           ("enc_mode", False), ("enc_mode", 1), ("attn_drop", False),
                           ("enc_channels", (48.0,96,192,384,512))):
            changed = copy.deepcopy(actual); changed[key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, "config differs"):
                    p.config_contract(changed, public)
        actual["enc_mode"] = False; public["enc_mode"] = False
        with self.assertRaisesRegex(ValueError, "encoder-only"):
            p.config_contract(actual, public)

    def test_fixed_input_device_and_source_whitelist_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"out"; out.mkdir()
            args = mock.Mock(source_dir=str(root/"source"), weight=str(root/"w/model.pth"), config=str(root/"c/config.json"),
                             dev_dir=str(root/"dev"), scene_dir=str(root/"scene"))
            with self.assertRaisesRegex(ValueError, "scene0392"):
                p.execute(args, out, lambda *a:None)
            args.scene_dir = str(p.SCENE_PATH)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"0"}):
                with self.assertRaisesRegex(ValueError, "GPU7"):
                    p.execute(args, out, lambda *a:None)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"7"}):
                with self.assertRaisesRegex(ValueError, "source"):
                    p.execute(args, out, lambda *a:None)
            self.assertNotIn("torch", sys.modules)
            self.assertNotIn("sonata", sys.modules)
            with self.assertRaisesRegex(ValueError, "escapes"):
                p.under(root, "../outside")

    def test_failure_and_wall_budget_never_retry_or_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"oom"
            with mock.patch.object(p, "execute", side_effect=RuntimeError("CUDA out of memory")) as execute:
                rc = p.main(argv(root, out))
            self.assertEqual(rc, 1); self.assertEqual(execute.call_count, 1)
            status = p.read_json(out/"summary.json")
            self.assertEqual(status["status"], "failed")
            self.assertFalse(status["smoke_passed"])
            self.assertFalse(status["method_success"])
            self.assertFalse(status["unlock_locked_validation"])
            with self.assertRaisesRegex(ValueError, "nonempty"):
                p.main(argv(root, out))
            out = root/"wall"
            code = ("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('smoke',sys.argv[1]); "
                    "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a: time.sleep(10); "
                    "sys.exit(p.main(sys.argv[2:]))")
            command = [sys.executable, "-I", "-B", "-c", code, p.__file__]+argv(root,out)+["--wall-seconds","0.05"]
            result = subprocess.run(command, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 2, result.stderr.decode(errors="replace"))
            for name in ("summary.json","run.json","progress.json"):
                state = p.read_json(out/name)
                self.assertEqual(state["status"], "budget_exhausted")
                self.assertEqual(state["total"], 1)
                self.assertFalse(state["completed"])
                self.assertFalse(state["smoke_passed"])
            self.assertFalse((out/"features.npz").exists())
            with self.assertRaisesRegex(ValueError, "budget"):
                p.main(argv(root,root/"bad_budget")+["--wall-seconds","181"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
