#!/usr/bin/env python3
"""N7 source-cache CPU contract tests; fake extraction is only an IO fixture.
No source weights, scene geometry, Torch, or real forward are loaded in these tests.
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("n7_source_cache", Path(__file__).with_name("cache_source.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def synthetic_identity(n=7135, scans=237, rooms=191):
    names = [f"scene{r:04d}_00" for r in range(rooms)] + [f"scene{r:04d}_01" for r in range(scans - rooms)]
    scene = np.array([names[i % scans] for i in range(n)])
    ids = np.arange(n, dtype=np.int64) // scans
    coord = np.column_stack((np.arange(n) % scans, ids, np.zeros(n))).astype(np.float32)
    identity = dict(scene=scene, point_id=ids, coord=coord)
    manifest = dict(memory_scenes=names, scene_records=[dict(scene=s, checks=dict(raw_points=int(ids[scene == s].max()) + 2)) for s in names])
    return identity, manifest


def fake_extract(identity, row):
    """Known dummy values verify selection only; not claims about source probabilities."""
    n = row["raw_points"]; indices = np.array(row["bank_rows"]); ids = identity["point_id"][indices]
    coord = np.zeros((n, 3), dtype=np.float32); coord[ids] = identity["coord"][indices]
    prob = np.full((n, 57), 1/57, dtype=np.float32)
    feat = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None], (n, 256)).copy()
    return dict(point_id=np.arange(n, dtype=np.int64), coord=coord, prob=prob, feat=feat,
                timings=dict(total_s=.01, fragments=1, forward_s=.005),
                checks=dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True, amp=False,
                            scene_seed=row["seed"], raw_points=n, min_point_visits=1))


def cli(root):
    return ["--bank-dir", str(root/"bank"), "--dev-dir", str(root/"dev"), "--out-dir", str(root/"out"), "--wall-seconds", ".05"]


class SourceCacheTests(unittest.TestCase):
    def test_exact_7135_identity_237_scans_191_rooms_and_assembly(self):
        identity, manifest = synthetic_identity()
        rows = p.plan_rows(identity, manifest)
        self.assertEqual(len(rows), 237)
        self.assertEqual(len({r["scene"][:9] for r in rows}), 191)
        parts = [p.select_rows(fake_extract(identity, row), identity, row) for row in rows]
        joined = p.assemble(identity, parts[::-1])
        self.assertEqual(set(joined), p.OUTPUT_KEYS)
        self.assertEqual(joined["prob"].shape, (7135, 57))
        self.assertEqual(joined["feat"].shape, (7135, 256))
        np.testing.assert_array_equal(joined["row_index"], np.arange(7135))
        for key in p.IDENTITY_KEYS:
            np.testing.assert_array_equal(joined[key], identity[key])
        np.testing.assert_array_equal(joined["feat"][:, 0], identity["point_id"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p.assemble(identity, parts[:-1])
        with self.assertRaisesRegex(ValueError, "twice"):
            p.assemble(identity, parts + [parts[0]])

    def test_shuffled_ids_coordinates_seeds_and_wrong_scene_fail(self):
        identity, manifest = synthetic_identity(); row = p.plan_rows(identity, manifest)[0]
        result = fake_extract(identity, row)
        for key, value in (("point_id", result["point_id"][::-1]), ("prob", result["prob"].astype(np.float64))):
            with self.assertRaises(ValueError):
                p.select_rows(dict(result, **{key:value}), identity, row)
        coord = result["coord"].copy(); coord[0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "bytes"):
            p.select_rows(dict(result, coord=coord), identity, row)
        with self.assertRaisesRegex(ValueError, "RNG"):
            p.select_rows(dict(result, checks=dict(result["checks"], scene_seed=row["seed"] + 1)), identity, row)
        with self.assertRaisesRegex(ValueError, "scene/row"):
            p.select_rows(result, identity, dict(row, scene="scene0999_00"))
        ids = identity["point_id"].copy(); ids[237] = ids[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p.plan_rows(dict(identity, point_id=ids), manifest)
        self.assertEqual(p.scene_seed("scene0000_00"), int(p.json_sha([20261106,"train","scene0000_00"])[:8],16))

    def test_bank_reads_only_identity_not_labels_features_or_patch(self):
        identity, _ = synthetic_identity()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bank.npz"
            np.savez(path, **identity, label=np.array(["FORBIDDEN"],dtype=object), feat=np.array(["FORBIDDEN"],dtype=object), patch=np.array(["FORBIDDEN"],dtype=object))
            loaded = p.read_bank_identity(path)
            self.assertEqual(set(loaded), set(p.IDENTITY_KEYS))
            for key in p.IDENTITY_KEYS:
                np.testing.assert_array_equal(loaded[key], identity[key])
        self.assertNotIn("torch",sys.modules)

    def test_failure_preserves_scene_commit_but_cannot_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"
            def partial(bank,dev,out,progress,publish):
                path=out/"scenes"/"scene0000_00"; path.mkdir(parents=True)
                p.save_npz(path/"source_rows.npz",dict(fixture=np.array([1])))
                p.write_json(path/"commit.json",dict(status="committed"))
                publish("manifest.json",dict(status="running",commits={"scene0000_00":"fixture"}))
                raise ValueError("fixture extraction failure")
            with mock.patch.object(p,"execute",side_effect=partial),contextlib.redirect_stdout(io.StringIO()):
                args=cli(root); args[-1]="10"
                self.assertEqual(p.main(args),1)
            self.assertTrue((out/"scenes/scene0000_00/commit.json").is_file())
            self.assertFalse((out/"cache_seal.json").exists())
            for name in ("manifest.json","run.json","progress.json"):
                state=p.read_json(out/name)
                self.assertEqual(state["status"],"failed")
                self.assertFalse(state["completed"] or state["calibration_allowed"])
            with self.assertRaisesRegex(ValueError,"nonempty"):
                p.main(args)

    def test_synthetic_complete_execute_seals_all_immutable_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bank=root/"bank"; dev=root/"dev"; out=root/"out"; project=root/"project"
            for folder in (bank,dev,out,project): folder.mkdir()
            identity, manifest=synthetic_identity(8,3,2)
            const=dict(POINTS=8,SCAN_COUNT=3,ROOM_COUNT=2,ROOT=project)
            files={name:project/name for name in ("extractor.py","config.py","weight.pth","registration.txt")}
            for name,path in files.items(): path.write_text(name)
            const.update(EXTRACTOR=files["extractor.py"],CONFIG=files["config.py"],CHECKPOINT=files["weight.pth"],
                         EXTRACTOR_SHA=p.sha(files["extractor.py"]),CONFIG_SHA=p.sha(files["config.py"]),CHECKPOINT_SHA=p.sha(files["weight.pth"]),REGISTRATION_SHA=p.sha(files["registration.txt"]))
            np.savez(bank/"control_memory.npz",**identity,label=np.array(["FORBIDDEN"],dtype=object),feat=np.array(["FORBIDDEN"],dtype=object),patch=np.array(["FORBIDDEN"],dtype=object))
            const["CONTROL_SHA"]=p.sha(bank/"control_memory.npz")
            manifest.update(status="completed",control_nodes=8,control_memory_sha256=const["CONTROL_SHA"],seed=p.SEED,num_classes=57,num_base=12,
                            config_sha256=const["CONFIG_SHA"],checkpoint_sha256=const["CHECKPOINT_SHA"],feature_io_sha256=const["EXTRACTOR_SHA"],
                            model_sha256_before=p.MODEL_SHA,model_sha256_after=p.MODEL_SHA,source_sha256={})
            p.write_json(bank/"manifest.json",manifest);const["BANK_SHA"]=p.sha(bank/"manifest.json")
            p.write_json(dev/"run.json",dict(status="completed",identity=dict(bank_manifest_sha256=const["BANK_SHA"],partition="development"),model_sha256_before=p.MODEL_SHA,model_sha256_after=p.MODEL_SHA))
            const["DEV_SHA"]=p.sha(dev/"run.json")
            class FakeExtractor:
                data_root=project/"data"
                config_sha256=const["CONFIG_SHA"]
                checkpoint_sha256=const["CHECKPOINT_SHA"]
                support_manifest=dict(path=str(files["registration.txt"]))
                def sha256_model(self): return p.MODEL_SHA
                def extract_scene(self,scene,split):
                    if split!="train": raise AssertionError("wrong split")
                    row=next(r for r in p.plan_rows(identity,manifest) if r["scene"]==scene)
                    return fake_extract(identity,row)
            extractor=FakeExtractor()
            for scene in manifest["memory_scenes"]:
                folder=extractor.data_root/"train"/scene;folder.mkdir(parents=True)
                for key in p.GEOMETRY: (folder/(key+".npy")).write_bytes(b"synthetic geometry hash only")
            fake_torch=mock.Mock()
            with mock.patch.multiple(p,**const),mock.patch.object(p,"load_extractor",return_value=(extractor,fake_torch,dict(fixture=True))),mock.patch.object(p,"state_snapshot",return_value=dict(fixture=True)):
                result=p.execute(bank,dev,out,lambda *a:None,lambda name,value:p.write_json(out/name,value))
            seal=p.read_json(out/"cache_seal.json")
            self.assertEqual(seal["cache_kind"],"source");self.assertEqual(seal["schema_version"],1)
            self.assertEqual(len(seal["files"]),4+2*3)
            self.assertTrue(result["completed"])
            self.assertFalse(seal["labels_read"] or seal["method_success"] or seal["formal_eligible"])
            for name,digest in seal["files"].items(): self.assertEqual(p.sha(out/name),digest)
            with np.load(out/"source_support.npz",allow_pickle=False) as f:
                self.assertEqual(set(f.files),p.OUTPUT_KEYS)
                np.testing.assert_array_equal(f["point_id"],identity["point_id"])

    def test_budget_worker_and_final_write_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('src',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a:time.sleep(5); sys.exit(p.main(sys.argv[2:]))")
            done=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+cli(root),capture_output=True,timeout=15)
            self.assertEqual(done.returncode,2,done.stderr.decode(errors="replace"))
            self.assertEqual(p.read_json(root/"out/manifest.json")["status"],"budget_exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write=p.write_json
            def delayed(path,value):
                if path.name=="progress.json" and value.get("status")=="completed": time.sleep(.08)
                write(path,value)
            with mock.patch.object(p,"execute",return_value=dict(status="completed",completed=True)),mock.patch.object(p,"write_json",side_effect=delayed),mock.patch.object(p.threading,"Timer"),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(cli(root)),2)
            state=p.read_json(root/"out/manifest.json")
            self.assertEqual(state["status"],"budget_exhausted")
            self.assertFalse(state["completed"] or state["calibration_allowed"])


if __name__=="__main__":
    unittest.main(verbosity=2)
