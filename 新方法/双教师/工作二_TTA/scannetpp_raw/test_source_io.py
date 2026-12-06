"""Synthetic source factory checks with no model, data or downloaded code execution."""
from pathlib import Path
import os
import types
import unittest
from unittest import mock

import source_io as io


class AttrDict(dict):
    __getattr__ = dict.__getitem__


def context(dataset="scpp", shot=1):
    sources = io._REQUIRED_COMMON | io._REQUIRED_DATASET[dataset]
    entry = dict(dataset=dataset, shot=shot, regis=1,
                 num_classes=30 if dataset == "scpp" else 57, num_base=12,
                 config_path="/synthetic/config.py", checkpoint_path="/synthetic/regis1/model.pth",
                 support_path="/synthetic/support.txt", config_sha256="a" * 64,
                 checkpoint_sha256="b" * 64, support_sha256="c" * 64,
                 source_sha256={key: "d" * 64 for key in sources})
    return dict(entry=entry, seed=123, physical_gpu=7)


def fake_extractor(ctx):
    entry = ctx["entry"]
    pp = entry["dataset"] == "scpp"
    reg = AttrDict(type="ScanNetPPDataset_REGIS" if pp else "ScanNet200Dataset_REGIS",
                   seed=10, k_shot=entry["shot"], split=io.pp_io.TRAIN_SPLIT if pp else "train")
    train = AttrDict(type="ScanNetPPDataset_DualTeacherAnchorTrain" if pp else "ScanNet200Dataset_DualTeacherAnchorTrain",
                     dual_teacher_strict=True)
    data = AttrDict(train=train, regis1=reg)
    cfg = AttrDict(train=AttrDict(type="GFS_VL_DualTeacherAccum_Trainer"), data=data,
                   k_shot=entry["shot"], regis_train_list=["regis1"])
    return types.SimpleNamespace(root=Path("/synthetic").resolve(), cfg=cfg,
        config_path=Path(entry["config_path"]).resolve(), weight_path=Path(entry["checkpoint_path"]).resolve(),
        config_sha256=entry["config_sha256"], checkpoint_sha256=entry["checkpoint_sha256"],
        num_classes=entry["num_classes"], num_base=12, shot=entry["shot"], regis=1,
        source_sha256=entry["source_sha256"].copy(),
        support_manifest=dict(path=entry["support_path"], sha256=entry["support_sha256"], entries=[]),
        load_eval_labels=lambda *args: "FORBIDDEN")


def digest(ctx, path):
    entry = ctx["entry"]
    p = Path(path).resolve()
    if p == Path(entry["config_path"]).resolve():
        return entry["config_sha256"]
    if p == Path(entry["support_path"]).resolve():
        return entry["support_sha256"]
    if p == io.pp_io._PARENT_PATH.resolve():
        return io._PARENT_SHA256
    raise AssertionError(str(path))


class FactoryTest(unittest.TestCase):
    def construct(self, ctx, extractor=None):
        obj = extractor or fake_extractor(ctx)
        cls_path = mock.patch.object(io.pp_io, "FrozenExtractor", return_value=obj) if ctx["entry"]["dataset"] == "scpp" else mock.patch.object(io.pp_io._parent, "FrozenExtractor", return_value=obj)
        with mock.patch.object(Path, "is_file", return_value=True), \
             mock.patch.object(io, "_root_and_sources", return_value=Path("/synthetic").resolve()), \
             mock.patch.object(io, "_sha256", side_effect=lambda path: digest(ctx, path)), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,7"}), cls_path as factory:
            result = io.create_extractor(ctx)
        return result, factory

    def test_factories_and_authorization(self):
        for dataset in ("sc200", "scpp"):
            for shot in (1, 5):
                ctx = context(dataset, shot)
                extractor, factory = self.construct(ctx)
                self.assertEqual((extractor.num_classes, extractor.num_base, extractor.shot),
                                 (30 if dataset == "scpp" else 57, 12, shot))
                self.assertEqual(factory.call_args.kwargs["device"], "cuda:1")
                self.assertEqual(factory.call_args.kwargs["seed"], 123)
                if dataset == "sc200":
                    with self.assertRaises(io.SourceIOError):
                        extractor.load_eval_labels("scene0001_00")
                else:
                    self.assertEqual(factory.call_args.kwargs["expected_metadata"]["shot"], shot)

    def test_physical_groups(self):
        self.assertEqual(io.physical_group(context("sc200"), "scene0123_05"), "scene0123")
        self.assertEqual(io.physical_group(context(), "ABCDEF1234_15"), "abcdef1234")
        for dataset, invalid in (("sc200", "scene0123"), ("scpp", "012345abcd_bad")):
            with self.assertRaises(io.SourceIOError):
                io.physical_group(context(dataset), invalid)

    def test_config_and_extractor_mismatch(self):
        for change in ("trainer", "strict", "shot", "regis", "checkpoint", "support", "source"):
            ctx = context()
            obj = fake_extractor(ctx)
            if change == "trainer": obj.cfg.train.type = "other"
            if change == "strict": obj.cfg.data.train.dual_teacher_strict = False
            if change == "shot": obj.cfg.k_shot = 5
            if change == "regis": obj.cfg.data.regis1.seed = 20
            if change == "checkpoint": obj.weight_path = Path("/other")
            if change == "support": obj.support_manifest["path"] = "/other"
            if change == "source": obj.source_sha256[next(iter(obj.source_sha256))] = "0" * 64
            with self.subTest(change=change), self.assertRaises(io.SourceIOError):
                self.construct(ctx, obj)

    def test_entry_rejects_invalid_values(self):
        for field, value in (("dataset", "wrong"), ("num_classes", 57), ("num_base", True),
                             ("shot", 2), ("regis", 0)):
            ctx = context()
            ctx["entry"][field] = value
            with self.subTest(field=field), self.assertRaises(io.SourceIOError):
                io._entry(ctx)

    def test_cuda_visibility(self):
        ctx = context()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}), self.assertRaises(io.SourceIOError):
            io.create_extractor(ctx)
        ctx["physical_gpu"] = True
        with self.assertRaises(io.SourceIOError):
            io.create_extractor(ctx)

    def test_source_ledger_checks(self):
        ctx = context()
        entry = ctx["entry"]
        root = Path("/synthetic").resolve()
        cfg = root / "config.py"
        with mock.patch.object(Path, "is_file", return_value=True), mock.patch.object(io, "_sha256", return_value="d" * 64):
            self.assertEqual(io._root_and_sources(cfg, entry), root)
            bad = dict(entry, source_sha256=dict(entry["source_sha256"], **{"pointcept/../escape": "d" * 64}))
            with self.assertRaises(io.SourceIOError):
                io._root_and_sources(cfg, bad)
            bad = dict(entry, source_sha256={})
            with self.assertRaises(io.SourceIOError):
                io._root_and_sources(cfg, bad)
        with mock.patch.object(Path, "is_file", return_value=True), mock.patch.object(io, "_sha256", return_value="0" * 64), self.assertRaises(io.SourceIOError):
            io._root_and_sources(cfg, entry)


if __name__ == "__main__":
    unittest.main()
