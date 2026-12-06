import copy
import unittest

import numpy as np

from scannetpp_raw import support


def parent(scene):
    return scene.rsplit("_", 1)[0]


class FakeExtractor:
    num_base = 2
    num_classes = 4
    regis = 1
    seed = 17

    def __init__(self, shot=1, same_parent=False):
        self.shot = shot
        self.scenes = ["a_0", "a_1", "b_0", "c_0", "query_0"]
        self.entries = []
        for cls in (2, 3):
            for index in range(shot):
                scene = ("n_%d" % index if same_parent else "n%d_0" % index)
                self.entries.append({"scene": scene, "class_id": cls})
                if scene not in self.scenes:
                    self.scenes.append(scene)
        self.support_manifest = {"entries": self.entries, "shot": shot, "regis": 1,
                                 "path": "fake-registration", "sha256": "fake"}
        self.base_reads = []
        self.support_reads = []
        self.extractions = []
        self.bad_labels = False
        self.bad_features = False
        self.same_forward = True
        self.single_point = False

    def list_scenes(self, split):
        assert split == "train"
        return list(reversed(self.scenes))

    def _labels(self):
        return np.repeat(np.arange(4, dtype=np.int64), 4)

    def load_base_labels(self, scene, split):
        assert split == "train"
        self.base_reads.append(scene)
        labels = self._labels()
        return np.where(labels < self.num_base, labels, -1)

    def load_authorized_support_labels(self, scene, allowed_class_ids, allow_base=True):
        assert allow_base
        allowed = {e["class_id"] for e in self.entries if e["scene"] == scene}
        if not set(allowed_class_ids) <= allowed:
            raise AssertionError("unregistered novel requested")
        self.support_reads.append((scene, tuple(allowed_class_ids)))
        labels = self._labels()
        if self.bad_labels:
            return labels
        mask = (labels < self.num_base) | np.isin(labels, allowed_class_ids)
        if self.single_point:
            mask &= np.arange(len(labels)) % 4 == 0
        return np.where(mask, labels, -1)

    def extract_scene(self, scene, split):
        assert split == "train"
        self.extractions.append(scene)
        n = len(self._labels())
        coord = np.zeros((n, 3), dtype=np.float32)
        coord[:, 0] = np.arange(n) / 1000
        feat = np.ones((n, 256), dtype=np.float32)
        if self.bad_features:
            feat[0] = 0
        return {"point_id": np.arange(n, dtype=np.int64), "coord": coord,
                "feat": feat, "prob": np.full((n, 4), 0.25, dtype=np.float32),
                "checks": {"same_forward": self.same_forward, "point_id_is_raw_row": True,
                           "query_gt_loaded": False}}


class SupportTests(unittest.TestCase):
    def make_plan(self, ex):
        return support.make_support_plan(ex, parent, 17, query_parents=["query"])

    def test_plan_base_distinct_parents_and_excludes_query_novel(self):
        ex = FakeExtractor()
        plan = self.make_plan(ex)
        for cls in ("0", "1"):
            chosen = plan["class_scenes"][cls]
            self.assertEqual(len({parent(s) for s in chosen}), 2)
            self.assertNotIn("n0", {parent(s) for s in chosen})
            self.assertEqual(sum(plan["class_budgets"][cls].values()), 8)
        self.assertNotIn("query_0", ex.base_reads)
        self.assertEqual(len(ex.base_reads), len(set(ex.base_reads)))
        self.assertEqual(ex.support_reads, [])
        self.assertTrue(all(len(row["masked_labels_sha256"]) == 64 for row in plan["base_inspection"]))

    def test_repeat_plan_is_stable(self):
        one = self.make_plan(FakeExtractor())
        two = self.make_plan(FakeExtractor())
        self.assertEqual(one, two)

    def test_unregistered_labels_rejected(self):
        ex = FakeExtractor()
        plan = self.make_plan(ex)
        ex.bad_labels = True
        with self.assertRaisesRegex(support.SupportError, "unauthorized"):
            support.build(ex, plan, parent, 17)

    def test_build_deduplicates_and_one_extraction(self):
        ex = FakeExtractor()
        plan = self.make_plan(ex)
        bank, manifest = support.build(ex, plan, parent, 17)
        self.assertEqual(len(ex.extractions), len(set(ex.extractions)))
        self.assertEqual(set(ex.extractions), set(plan["scenes"]))
        keys = list(zip(bank["scene"], bank["point_id"], bank["label"]))
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(bank), {"scene", "point_id", "coord", "feat", "label", "room", "p0"})
        self.assertEqual(bank["scene"].dtype.kind, "U")
        self.assertEqual(bank["point_id"].dtype, np.int64)
        self.assertEqual(bank["feat"].dtype, np.float32)
        self.assertEqual(len(bank["label"]), 24)
        for cls in range(4):
            self.assertEqual(manifest["class_statistics"][str(cls)]["points"], 8 if cls < 2 else 4)
        self.assertTrue(all(parent(s) == r for s, r in zip(bank["scene"], bank["room"])))

    def test_smoke_only_one_scene_and_no_full_coverage_requirement(self):
        ex = FakeExtractor()
        plan = self.make_plan(ex)
        bank, manifest = support.build(ex, plan, parent, 17, check="smoke")
        self.assertEqual(len(ex.extractions), 1)
        self.assertEqual(manifest["mode"], "smoke")
        self.assertLess(len(np.unique(bank["label"])), ex.num_classes)

    def test_shot5_requires_two_physical_groups_per_class(self):
        ex = FakeExtractor(shot=5, same_parent=True)
        plan = self.make_plan(ex)
        with self.assertRaisesRegex(support.SupportError, "physical groups"):
            support.build(ex, plan, parent, 17)
        self.assertEqual(ex.extractions, [])
        ex = FakeExtractor(shot=5)
        plan = self.make_plan(ex)
        bank, manifest = support.build(ex, plan, parent, 17)
        self.assertIsNone(support.make_fold_ids(bank, 5))
        self.assertTrue(all(v["groups"] >= 2 for v in manifest["class_statistics"].values()))

    def test_folds_are_balanced_per_class_and_permutation_invariant(self):
        ex = FakeExtractor()
        bank, _ = support.build(ex, self.make_plan(ex), parent, 17)
        folds = support.make_fold_ids(bank, 1)
        for cls in range(4):
            self.assertEqual(set(folds[bank["label"] == cls]), {0, 1})
        order = np.random.RandomState(4).permutation(len(folds))
        shuffled = {key: value[order] for key, value in bank.items()}
        self.assertTrue(np.array_equal(support.make_fold_ids(shuffled, 1), folds[order]))
        short = {key: value[:1] for key, value in bank.items()}
        with self.assertRaises(support.SupportError):
            support.make_fold_ids(short, 1)

    def test_bad_support_and_plan_fail_closed(self):
        for failure in ("bad_features", "same_forward"):
            ex = FakeExtractor()
            plan = self.make_plan(ex)
            setattr(ex, failure, failure != "same_forward")
            with self.assertRaises(support.SupportError):
                support.build(ex, plan, parent, 17)
        ex = FakeExtractor()
        ex.single_point = True
        original_base = ex.load_base_labels
        def reduced_base(scene, split):
            labels = original_base(scene, split)
            return np.where(np.arange(len(labels)) % 4 == 0, labels, -1)
        ex.load_base_labels = reduced_base
        plan = self.make_plan(ex)
        with self.assertRaisesRegex(support.SupportError, "support points"):
            support.build(ex, plan, parent, 17)
        ex = FakeExtractor()
        plan = self.make_plan(ex)
        changed = copy.deepcopy(plan)
        changed["scenes"].pop()
        with self.assertRaisesRegex(support.SupportError, "hash"):
            support.build(ex, changed, parent, 17)
        self.assertEqual(ex.extractions, [])

    def test_invalid_registration_and_query_overlap(self):
        ex = FakeExtractor()
        ex.entries[0]["class_id"] = 0
        with self.assertRaises(support.SupportError):
            self.make_plan(ex)
        ex = FakeExtractor()
        with self.assertRaisesRegex(support.SupportError, "query"):
            support.make_support_plan(ex, parent, 17, query_parents=["n0"])


if __name__ == "__main__":
    unittest.main()
