"""五项关键 CPU 合成测试；不读数据集、不创建缓存/结果文件、不访问 CUDA。

python -I -B test_development.py [--code-root /absolute/verify04]
"""
import argparse
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
loader = importlib.util.spec_from_file_location("round2_development", HERE / "run_development.py")
dev = importlib.util.module_from_spec(loader)
loader.loader.exec_module(dev)
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--code-root", default=str(HERE.parent / "run_snapshots/verify04"))
args, remaining = parser.parse_known_args()
OLD = dev.load_old_code(args.code_root)


def fixture():
    generator = torch.Generator(device="cpu").manual_seed(917)
    base = torch.eye(256)[:12].clone()
    state = {"base_proto": base}
    for i, shape in ((0, (256, 256)), (2, (256, 256)), (4, (1, 256))):
        state[f"classifier.{i}.weight"] = torch.randn(shape, generator=generator) * .08
    entries, registered, train_ids, val_ids = [], [], [], []
    for c in range(12, 16):
        for k in range(3):
            parent = f"{100 + c * 10 + k:010x}"
            relative = "train_grid1mm_chunk6x6_stride3x3/" + parent + "_0"
            row = dict(relative_path=relative, scene=parent + "_0", parent_scene=parent, chunk=0,
                       raw_class_id=c + 50, internal_class_id=c, shot=5, trial=1)
            registered.append(row)
            feature = torch.randn(12, 256, generator=generator)
            feature[:7, c + 20] += 4
            entries.append(dict(entry_id=relative, parent_scene=parent, authorized_class_id=c,
                split="train", protocol_sha256="synthetic", source_checkpoint_sha256=OLD.cache.SOURCE_SHA256,
                features=feature, support_target=torch.tensor([c] * 7 + [-1] * 5, dtype=torch.int64),
                point_id=torch.arange(12, dtype=torch.int64)))
            (train_ids if k < 2 else val_ids).append(relative)
    reg = dict(protocol_sha256="synthetic", shot=5, trial=1, entries=registered)
    lookup = {e["entry_id"]: e for e in entries}
    fold = dict(fold_id=1, train_entry_ids=train_ids, val_entry_ids=val_ids,
        train_parents=sorted(lookup[i]["parent_scene"] for i in train_ids),
        val_parents=sorted(lookup[i]["parent_scene"] for i in val_ids))
    fold["fold_sha256"] = dev.digest(fold)
    return state, entries, reg, fold


def candidate(cid="B1"):
    spec = OLD.cache.read_json(HERE / "development_spec_v1.json")
    return next(c for c in spec["candidates"] if c["id"] == cid)


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.state, self.entries, self.reg, self.fold = fixture()
        self.train, self.val, self.train_reg, self.val_reg = dev.split_fold(
            OLD, self.entries, self.reg, self.fold, synthetic=True)

    def test_fold_entry_parent_and_exact_registration_whitelists(self):
        self.assertEqual(len(self.train), 8)
        self.assertEqual(len(self.val), 4)
        with self.assertRaises(ValueError):
            dev.split_fold(OLD, self.entries, self.reg, self.fold)  # Real execution requires 18 classes.
        bad = copy.deepcopy(self.fold)
        bad["train_entry_ids"][0] = bad["val_entry_ids"][0]
        with self.assertRaises(ValueError):
            dev.split_fold(OLD, self.entries, self.reg, bad, synthetic=True)
        bad = copy.deepcopy(self.fold)
        bad["train_parents"].append(bad["val_parents"][0])
        with self.assertRaises(ValueError):
            dev.split_fold(OLD, self.entries, self.reg, bad, synthetic=True)
        with self.assertRaises(ValueError):
            dev.whitelist(self.train + self.val[:1], self.fold["train_entry_ids"], self.fold["train_parents"])
        self.assertEqual({e["relative_path"] for e in self.train_reg["entries"]}, set(self.fold["train_entry_ids"]))

    def test_imprint_train_only_copy_independent_thresholds_and_near_zero(self):
        c = candidate("R2_AWARE")
        head, info, aware = dev.prepare_head(OLD, self.state, c, self.train, self.fold, 20261106)
        for e in self.val:
            e["features"].fill_(float("nan"))  # Would fail immediately if val influenced fitting.
        again, info2, aware2 = dev.prepare_head(OLD, self.state, c, self.train, self.fold, 20261107)
        torch.testing.assert_close(head.novel_proto[:4], again.novel_proto[:4], rtol=0, atol=0)
        torch.testing.assert_close(aware["thresholds"], aware2["thresholds"], rtol=0, atol=0)
        self.assertEqual(info["training_entry_ids"], sorted(self.fold["train_entry_ids"]))
        for p, q in zip(head.classifier.parameters(), head.classifier_n.parameters()):
            self.assertNotEqual(p.data_ptr(), q.data_ptr())
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        for cidx in range(12, 16):
            entry_units, similarity = [], []
            for e in self.train:
                if e["authorized_class_id"] == cidx:
                    positive = e["features"][e["support_target"] == cidx]
                    unit = F.normalize(dev.residual(positive, head.base_proto), dim=-1)
                    entry_units.append(F.normalize(unit.mean(0), dim=0))
                    similarity.append(unit @ aware["prototypes"][cidx - 12])
            expected = F.normalize(torch.stack(entry_units).mean(0), dim=0)
            torch.testing.assert_close(head.novel_proto[cidx - 12], expected)
            torch.testing.assert_close(aware["thresholds"][cidx - 12], torch.quantile(torch.cat(similarity), .1))
        bad = copy.deepcopy(self.train)
        bad[0]["features"].zero_()
        with self.assertRaises(ValueError):
            dev.prepare_head(OLD, self.state, c, bad, self.fold, 20261106)
        self.assertEqual(info["frozen_base_sha256"], info2["frozen_base_sha256"])

    def test_training_frozen_base_paired_sampling_orth_and_chunked_validation(self):
        hp = dict(passes=2, learning_rate=.001, weight_decay=.01, positive_points=3,
                  unlabelled_points=3, gradient_clip=5., source_confidence_threshold=.9)
        outcomes = []
        for cid in ("B1", "A1", "B2_ORTH"):
            head, info, aware = dev.prepare_head(OLD, self.state, candidate(cid), self.train, self.fold, 20261106)
            normalized = F.normalize(head.novel_proto, dim=-1)
            sim = normalized @ torch.cat((normalized, F.normalize(head.base_proto, dim=-1))).t()
            mask = torch.triu(torch.ones_like(sim), diagonal=1) == 1
            torch.testing.assert_close(dev.orthogonality_loss(head), sim[mask].abs().mean())
            with contextlib.redirect_stdout(io.StringIO()):
                trained = dev.train_candidate(OLD, head, self.train, self.train_reg, candidate(cid), hp,
                    seed=20261106, device="cpu", aware=aware, synthetic=True)
            self.assertTrue(all(trained["checks"].values()))
            self.assertEqual(trained["frozen_base_sha256"], info["frozen_base_sha256"])
            self.assertEqual(trained["steps"], 16)
            self.assertEqual(set(trained["exposure"].values()), {2})
            outcomes.append(trained)
        self.assertEqual(len({o["sampling_fingerprint"] for o in outcomes}), 1)
        a = dev.evaluate_entries(head, self.val, chunk_points=3)
        b = dev.evaluate_entries(head, self.val, chunk_points=12)
        self.assertTrue(all(a["checks"].values()))
        for x, y in zip(a["entries"], b["entries"]):
            self.assertEqual(x["positive_points"], 7)
            self.assertAlmostEqual(x["positive_ce"], y["positive_ce"], places=6)
            self.assertEqual(x["positive_point_ids_sha256"], y["positive_point_ids_sha256"])
        metrics = dev.aggregate_entries(a["entries"], self.val_reg)
        self.assertEqual(metrics["entries"], 4)
        self.assertNotIn("HM", metrics)

    def test_class_balanced_proxy_and_novel_aware_exclude_authorized(self):
        source = torch.full((5, 12), -8.)
        source[:3, 5] = 8.
        source[3:, 6] = 8.
        logits = torch.cat((source.clone(), torch.full((5, 18), -5.)), dim=-1).requires_grad_()
        logits.data[3:, 12:] = 9.
        labels = torch.tensor([-1, -1, 12, -1, -1])
        uniform, mask = dev.protection_loss(logits, source, labels)
        expected_uniform = OLD.train.forward_base_mass_loss(logits, source, mask)
        torch.testing.assert_close(uniform, expected_uniform)
        self.assertFalse(bool(mask[2]))
        balanced, _ = dev.protection_loss(logits, source, labels, mode="class_balanced")
        terms = (source.softmax(-1) * (source.log_softmax(-1) - logits.log_softmax(-1)[:, :12])).sum(-1)
        torch.testing.assert_close(balanced, (terms[:2].mean() + terms[3:].mean()) / 2)
        # Change class occupancy to verify equal-class means do not become point means.
        fewer_labels = labels.clone()
        fewer_labels[1] = 12
        balanced2, _ = dev.protection_loss(logits, source, fewer_labels, mode="class_balanced")
        torch.testing.assert_close(balanced2, balanced)
        residuals = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
        aware = dict(prototypes=torch.tensor([[1., 0.]]), thresholds=torch.tensor([.5]))
        loss, final = dev.protection_loss(logits, source, labels, mode="class_balanced_novel_aware",
                                        residuals=residuals, aware=aware)
        self.assertEqual(final.tolist(), [False, True, False, True, True])
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_entry_equal_aggregation_and_fixed_selection_all_fail_or_pass(self):
        rows = []
        for e in self.entries:
            index = len(rows)
            rows.append(dict(entry_id=e["entry_id"], class_id=e["authorized_class_id"], parent_scene=e["parent_scene"],
                positive_points=1 if index % 2 else 200, positive_accuracy=(index % 3) / 2., positive_ce=1.,
                unlabelled_points=10, proxy_points=2, proxy_mass_loss=.2, proxy_takeover=.1,
                proxy_cond_kl=0., proxy_full_kl=.2, proxy_source_mass=.8))
        metrics = dev.aggregate_entries(rows, self.reg)
        self.assertEqual(metrics["macro_positive_accuracy"], .5)
        self.assertAlmostEqual(metrics["proxy_mass_loss"], .2)
        with self.assertRaises(ValueError):
            dev.aggregate_entries(rows[:-1], self.reg)
        spec = OLD.cache.read_json(HERE / "development_spec_v1.json")
        dev.validate_spec(spec)
        summaries = {cid: dict(oof_by_seed={str(s): copy.deepcopy(metrics) for s in spec["seeds"]},
            fold_by_seed={f"{f}:{s}": copy.deepcopy(metrics) for f in spec["folds"] for s in spec["seeds"]},
            checks=dict(valid=True)) for cid in dev.CANDIDATES}
        selected = dev.select_candidates(summaries, spec)
        self.assertEqual(selected["selected_candidate"], "B1")
        self.assertFalse(selected["stable_improvement_found"])
        self.assertEqual(len(selected["checks_by_candidate"]), 8)
        for group in (summaries["R1_BALANCED"]["oof_by_seed"], summaries["R1_BALANCED"]["fold_by_seed"]):
            for m in group.values():
                m["macro_positive_accuracy"] += .01
                m["macro_positive_ce"] -= .01
        selected = dev.select_candidates(summaries, spec)
        self.assertEqual(selected["selected_candidate"], "R1_BALANCED")
        summaries["R1_BALANCED"]["oof_by_seed"][str(spec["seeds"][0])]["proxy_mass_loss"] = .3
        selected = dev.select_candidates(summaries, spec)
        self.assertEqual(selected["selected_candidate"], "B1")
        self.assertIn("both_seeds_mass_loss_le_B1", selected["checks_by_candidate"]["R1_BALANCED"]["failed_checks"])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
