"""Synthetic and static-only tests; do not import or execute downloaded code."""
import ast
import copy
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np

import feature_io as io


ASSETS = Path(__file__).resolve().parent.parent / "实验记录/20261109_scannetpp_raw/source_readonly_attempt1"


def static_literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        if node.args or any(k.arg is None for k in node.keywords):
            raise ValueError("unsupported dict call")
        return {k.arg: static_literal(k.value) for k in node.keywords}
    if isinstance(node, ast.Dict):
        return {static_literal(k): static_literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [static_literal(v) for v in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    return ast.literal_eval(node)


def static_assignment(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if len(nodes) != 1:
        raise ValueError("expected one assignment")
    return static_literal(nodes[0])


class FeatureIOTest(unittest.TestCase):
    def test_parent_scene(self):
        self.assertEqual(io.parent_scene("train/012345abcd_123"), "012345abcd")
        self.assertEqual(io.parent_scene("012345ABCD_1"), "012345abcd")
        self.assertEqual(io.parent_scene(r"val\012345abcd"), "012345abcd")
        for invalid in ("012345abc_1", "012345abcd_chunk1", "012345abcd_1_2", "../bad"):
            with self.subTest(invalid=invalid), self.assertRaises(io.ProtocolError):
                io.parent_scene(invalid)
        with self.assertRaises(io.ProtocolError):
            io.assert_scene_disjoint(["012345abcd_1"], ["012345abcd_2"])
        io.assert_scene_disjoint(["012345abcd_1"], ["012345abce"])

    def test_mask_shape_whitelist_and_order(self):
        mapping = tuple(range(29, -1, -1))
        raw = np.array([[29, 2], [17, 29], [0, 1], [99, 29], [-1, 29]])
        expected = np.array([0, 12, -1, -1, -1], dtype=np.int32)
        np.testing.assert_array_equal(io.mask_raw_labels(raw, [0, 12], mapping), expected)
        np.testing.assert_array_equal(io.mask_raw_labels(raw[:, 0], [0, 12], mapping), expected)
        self.assertEqual(io.mask_raw_labels(np.empty((0, 2), dtype=np.int32), [], mapping).shape, (0,))

    def test_mask_rejects_invalid_inputs(self):
        mapping = list(range(30))
        for raw in (np.array([100]), np.array([-2]), np.array([1.0]),
                    np.empty((3, 0), dtype=int), np.empty((1, 1, 1), dtype=int)):
            with self.subTest(raw=raw), self.assertRaises(io.ProtocolError):
                io.mask_raw_labels(raw, [0], mapping)
        for allowed in ([True], [-1], [30], [1.0]):
            with self.subTest(allowed=allowed), self.assertRaises(io.ProtocolError):
                io.mask_raw_labels(np.array([], dtype=int), allowed, mapping)
        for ids in (mapping[:-1], [0] * 30, mapping[:-1] + [100], mapping[:-1] + [True]):
            with self.subTest(ids=ids), self.assertRaises(io.ProtocolError):
                io.mask_raw_labels(np.array([], dtype=int), [], ids)

    def test_static_taxonomy_and_saved_recipes(self):
        io._check_constants(ASSETS / "top100.py")
        for config in ("cfg_k5_r1.py", "cfg_k5_r2.py"):
            test = static_assignment(ASSETS / config, "data")["test"]
            io._validate_test_recipe(test)
            mutations = []
            x = copy.deepcopy(test); x["transform"][-1]["return_inverse"] = False; mutations.append(x)
            x = copy.deepcopy(test); x["transform"][-1]["keys"] += ("instance",); mutations.append(x)
            x = copy.deepcopy(test); x["test_cfg"]["crop"]["mode"] = "random"; mutations.append(x)
            x = copy.deepcopy(test); x["test_cfg"]["post_transform"][-1]["feat_keys"] += ("segment",); mutations.append(x)
            x = copy.deepcopy(test); x["split"] = "val_chunks"; mutations.append(x)
            x = copy.deepcopy(test); x["cache"] = True; mutations.append(x)
            for bad in mutations:
                with self.assertRaises(io.ProtocolError):
                    io._validate_test_recipe(bad)

    def test_manifest_actual_text_and_rejections(self):
        for shot in (1, 5):
            source = (ASSETS / ("regis_k%d_r1.txt" % shot)).read_text(encoding="utf-8")
            def parse(text, name=None):
                with mock.patch.object(Path, "read_text", return_value=text), mock.patch.object(io, "sha256_file", return_value="synthetic"):
                    return io.parse_support_manifest(name or ("scpp_regis_%d_10.txt" % shot), shot, 1)
            manifest = parse(source)
            self.assertEqual(len(manifest["entries"]), 18 * shot)
            self.assertEqual({e["class_id"] for e in manifest["entries"]}, set(range(12, 30)))
            self.assertTrue(all(e["split"] == "train" and e["parent_scene"] == e["scene"].rsplit("_", 1)[0] for e in manifest["entries"]))
            lines = source.splitlines()
            for bad in ("\n".join(lines[:-1]), source + lines[0] + "\n",
                        source.replace(io.TRAIN_SPLIT + "/", "val/", 1),
                        source.replace(lines[0].split("\t")[0] + "\t", "0\t", 1)):
                with self.assertRaises(io.ProtocolError):
                    parse(bad)
            with self.assertRaises(io.ProtocolError):
                parse(source, "scpp_regis_5_20.txt")

    def test_authorized_support_only(self):
        extractor = object.__new__(io.FrozenExtractor)
        extractor.raw_class_ids = list(io.RAW_CLASS_IDS)
        extractor.num_base = 12
        extractor._support_classes = {"012345abcd_1": {12}}
        with mock.patch.object(extractor, "_read_labels", return_value="masked") as read:
            self.assertEqual(extractor.load_authorized_support_labels("012345abcd_1", [12]), "masked")
            self.assertEqual(read.call_args.args, ("012345abcd_1", "train", set(range(13))))
            extractor.load_authorized_support_labels("012345abcd_1", [12], allow_base=False)
            self.assertEqual(read.call_args.args[2], {12})
            for scene, classes in (("012345abcd_2", [12]), ("012345abcd_1", [13]), ("012345abcd_1", [True])):
                with self.assertRaises(io.ProtocolError):
                    extractor.load_authorized_support_labels(scene, classes)
            with self.assertRaises(io.ProtocolError):
                extractor.load_authorized_support_labels("012345abcd_1", [0], allow_base=False)
            self.assertEqual(read.call_count, 2)
        with self.assertRaises(io.ProtocolError):
            extractor.load_eval_labels("012345abcd")

    def test_query_boundary_and_raw_inverse(self):
        fragment = {key: object() for key in io.MODEL_REQUIRED_KEYS}
        self.assertEqual(io.query_model_input(fragment), fragment)
        for key in ("segment", "origin_segment", "label", "unknown"):
            with self.assertRaises(io.ProtocolError):
                io.query_model_input(dict(fragment, **{key: object()}))
        acc = io.FragmentAccumulator(2, 2, feature_dim=1)
        acc.add(np.array([0, 1]), np.array([[.7, .3], [.2, .8]]), np.array([[10], [20]]))
        prob, feat = acc.finish(np.array([1, 0, 1]), raw_count=3)
        np.testing.assert_allclose(prob, [[.2, .8], [.7, .3], [.2, .8]])
        np.testing.assert_array_equal(feat[:, 0], [20, 10, 20])
        with self.assertRaises(io.ProtocolError):
            io.restore_raw(np.zeros((2, 1)), np.array([2]), 1)

    def test_constructor_with_static_saved_config(self):
        class AttrDict(dict):
            __getattr__ = dict.__getitem__
        def attrs(value):
            if isinstance(value, dict):
                return AttrDict({key: attrs(item) for key, item in value.items()})
            if isinstance(value, list):
                return [attrs(item) for item in value]
            return value
        class Config:
            @staticmethod
            def fromfile(path, import_custom_modules=True):
                self.assertFalse(import_custom_modules)
                return cfg
        config_module = types.ModuleType("pointcept.utils.config")
        config_module.Config = Config
        modules = {"pointcept": types.ModuleType("pointcept"),
                   "pointcept.utils": types.ModuleType("pointcept.utils"),
                   "pointcept.utils.config": config_module}
        root = Path("synthetic-source").resolve()
        def digest(path):
            name = Path(path).as_posix()
            for rel, expected in io.SOURCE_SHA256.items():
                if name.endswith(rel):
                    return expected
            return "mock-sha256"
        for shot in (1, 5):
            cfg = attrs(dict(data=static_assignment(ASSETS / "cfg_k5_r1.py", "data"),
                             model=static_assignment(ASSETS / "cfg_k5_r1.py", "model"),
                             regis_train_list=["regis1"], k_shot=shot))
            cfg.data.regis1.k_shot = shot
            manifest = (ASSETS / ("regis_k%d_r1.txt" % shot)).read_text(encoding="utf-8")
            with mock.patch.object(io, "_find_root", return_value=root), \
                    mock.patch.object(io, "_check_constants"), \
                    mock.patch.object(io, "sha256_file", side_effect=digest), \
                    mock.patch.object(Path, "read_text", return_value=manifest), \
                    mock.patch.object(sys, "path", list(sys.path)), \
                    mock.patch.dict(sys.modules, modules):
                extractor = io.FrozenExtractor("unread-config", "unread-checkpoint", device="cpu")
            self.assertEqual((extractor.num_classes, extractor.num_base, extractor.shot, extractor.regis),
                             (30, 12, shot, 1))
            self.assertEqual(len(extractor.support_manifest["entries"]), 18 * shot)
            self.assertIsNone(extractor.model)
            with mock.patch.object(extractor, "_read_labels", return_value="base") as read:
                self.assertEqual(extractor.load_base_labels("012345abcd_0"), "base")
                self.assertEqual(set(read.call_args.args[2]), set(range(12)))
                with self.assertRaises(io.ProtocolError):
                    extractor.load_base_labels("012345abcd", "val")

    def test_geometry_only_and_inherited_methods(self):
        for name in ("_ensure_model", "_rng", "sha256_model", "extract_scene"):
            self.assertIs(getattr(io.FrozenExtractor, name), getattr(io._parent.FrozenExtractor, name))
        extractor = object.__new__(io.FrozenExtractor)
        test = static_assignment(ASSETS / "cfg_k5_r1.py", "data")["test"]
        extractor.cfg = types.SimpleNamespace(data=types.SimpleNamespace(test=test))
        extractor.data_root = Path("synthetic")
        extractor._datasets = {}
        extractor.list_scenes = lambda split: ["012345abcd_0"]
        extractor._scene_path = lambda scene, split: Path("synthetic") / scene
        class DefaultDataset:
            def __init__(self, **kwargs):
                self.data_list = self.get_data_list()
        defaults = types.ModuleType("pointcept.datasets.defaults")
        defaults.DefaultDataset = DefaultDataset
        files = []
        def load(path, allow_pickle):
            self.assertFalse(allow_pickle)
            files.append(Path(path).name)
            return np.ones((3, 3), dtype=np.float32)
        with mock.patch.dict(sys.modules, {"pointcept": types.ModuleType("pointcept"),
                                          "pointcept.datasets": types.ModuleType("pointcept.datasets"),
                                          "pointcept.datasets.defaults": defaults}), mock.patch.object(io.np, "load", side_effect=load):
            dataset = extractor._dataset("train")
            result = dataset.get_data(0)
        self.assertEqual(files, ["coord.npy", "color.npy", "normal.npy"])
        np.testing.assert_array_equal(result["segment"], [-1, -1, -1])
        np.testing.assert_array_equal(dataset.raw_coord, np.ones((3, 3)))


if __name__ == "__main__":
    unittest.main()
