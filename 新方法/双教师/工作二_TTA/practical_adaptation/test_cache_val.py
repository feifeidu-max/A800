#!/usr/bin/env python3
"""CPU-only synthetic fixtures for the validation source cache worker."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest import mock
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("practical_cache_val", Path(__file__).with_name("cache_val.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def make_plan(root, count=12):
    data_root = Path(root)/"data"; scenes = []
    for i in range(count):
        scene = "scene%04d_00" % (100+i); folder = data_root/"val"/scene; folder.mkdir(parents=True)
        values = np.arange(12, dtype=np.float32).reshape(4, 3)+i
        geometry = {}
        for key in p.GEOMETRY:
            path = folder/(key+".npy"); np.save(path, values)
            geometry[key] = dict(path=str(path), sha256=p.sha(path))
        scenes.append(dict(scene=scene, physical_room=scene[:9], geometry=geometry))
    return dict(schema_version=1, partition="validation_development", split="val", source_seed=p.SEED,
                num_classes=57, num_base=12, data_root=str(data_root), bank_manifest_sha256=p.BANK_MANIFEST_SHA,
                excluded_support_room_count=191, excluded_locked_rooms=["scene0020"], scenes=scenes,
                labels_read=False, selection_used_labels=False, selection_used_predictions=False)


def extracted(item):
    coord = np.load(item["geometry"]["coord"]["path"], allow_pickle=False).astype(np.float32)
    n = len(coord)
    return dict(point_id=np.arange(n,dtype=np.int64), coord=coord, feat=np.ones((n,256),np.float32),
                prob=np.full((n,57),1/57,np.float32), timings=dict(fragments=2,prepare_s=.1,forward_s=.2,aggregate_s=.3,total_s=.6),
                checks=dict(same_forward=True,query_gt_loaded=False,point_id_is_raw_row=True,amp=False,
                            scene_seed=p.scene_seed(item["scene"]),raw_points=n,min_point_visits=1,max_point_visits=2))


def args_for(root, plan):
    root = Path(root); files = {}
    for name in ("extractor", "config", "checkpoint", "protocol", "helper", "registration"):
        files[name] = root/(name+".txt"); files[name].write_text("synthetic "+name,encoding="utf-8")
    plan_path = root/"plan.json"; p.write_json(plan_path, plan, exclusive=True)
    args = mock.Mock(scene_plan=str(plan_path), scene_plan_sha256=p.sha(plan_path),
                     extractor=str(files["extractor"]), extractor_sha256=p.sha(files["extractor"]),
                     config=str(files["config"]), config_sha256=p.sha(files["config"]),
                     checkpoint=str(files["checkpoint"]), checkpoint_sha256=p.sha(files["checkpoint"]),
                     protocol=str(files["protocol"]), protocol_sha256=p.sha(files["protocol"]),
                     worker_sha256=p.sha(p.__file__))
    patches = dict(EXTRACTOR_SHA=args.extractor_sha256, CONFIG_SHA=args.config_sha256,
                   CHECKPOINT_SHA=args.checkpoint_sha256, HELPER=files["helper"], HELPER_SHA=p.sha(files["helper"]),
                   REGISTRATION_SHA=p.sha(files["registration"]), SOURCE_SHA={})
    return args, patches, files


class FakeExtractor:
    def __init__(self, plan, registration):
        self.data_root = Path(plan["data_root"]); self.support_manifest = {"path":str(registration)}
        self.items = {item["scene"]:item for item in plan["scenes"]}; self.calls=[]
    def sha256_model(self): return p.MODEL_SHA
    def extract_scene(self, scene, split):
        assert split == "val"; self.calls.append(scene); return extracted(self.items[scene])


def fake_runtime(plan, registration):
    extractor = FakeExtractor(plan, registration)
    torch = mock.Mock(); helper = mock.Mock(); helper.state_snapshot.return_value = {"rng":{"fixture":"stable"},"backend":{"fixture":"stable"}}
    return extractor, torch, helper, {"fixture":True, "labels_read":False}


class CacheValTests(unittest.TestCase):
    def test_plan_and_fixed_seed_reject_duplicate_locked_or_bad_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = make_plan(tmp); self.assertEqual(len(p.validate_plan(plan)),12)
            self.assertEqual(p.scene_seed("scene0100_00"),int(p.json_sha([20261106,"val","scene0100_00"])[:8],16))
            bad = json.loads(json.dumps(plan)); bad["scenes"][1] = bad["scenes"][0]
            with self.assertRaises(ValueError): p.validate_plan(bad)
            bad = json.loads(json.dumps(plan)); bad["excluded_locked_rooms"] = [plan["scenes"][0]["physical_room"]]
            with self.assertRaisesRegex(ValueError,"locked"): p.validate_plan(bad)
            bad = json.loads(json.dumps(plan)); bad["scenes"][0]["geometry"]["coord"]["path"] += ".wrong"
            with self.assertRaisesRegex(ValueError,"path"): p.validate_plan(bad)
            bad = json.loads(json.dumps(plan)); bad["selection_used_labels"] = True
            with self.assertRaisesRegex(ValueError,"selection"): p.validate_plan(bad)

    def test_source_payload_raw_axis_dtypes_probabilities_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            item=make_plan(tmp)["scenes"][0]; obj=extracted(item); raw=obj["coord"].copy()
            arrays=p.validate_scene(obj,raw,item["scene"]); self.assertEqual(set(arrays),p.FIELDS)
            for key,value in (("point_id",obj["point_id"][::-1]),("feat",obj["feat"].astype(np.float64))):
                with self.assertRaises(ValueError): p.validate_scene(dict(obj,**{key:value}),raw,item["scene"])
            bad=raw.copy(); bad[0,0]=-0.0
            with self.assertRaisesRegex(ValueError,"coord"): p.validate_scene(obj,bad,item["scene"])
            badp=obj["prob"].copy(); badp[0]=0
            with self.assertRaisesRegex(ValueError,"probability"): p.validate_scene(dict(obj,prob=badp),raw,item["scene"])
            with self.assertRaisesRegex(ValueError,"contract"):
                p.validate_scene(dict(obj,checks=dict(obj["checks"],scene_seed=0)),raw,item["scene"])

    def test_complete_twelve_scenes_commit_seal_and_no_label_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); plan=make_plan(root); args,patches,files=args_for(root,plan)
            out=root/"out"; out.mkdir(); fake=fake_runtime(plan,files["registration"])
            with mock.patch.multiple(p,**patches),mock.patch.object(p,"load_source",return_value=fake):
                result=p.execute(args,out,lambda *a,**k:None,lambda:None)
            self.assertEqual(fake[0].calls,[s["scene"] for s in plan["scenes"]]); self.assertEqual(result["scene_count"],12)
            seal=p.read_json(out/"cache_seal.json"); self.assertEqual(len(seal["files"]),25)
            self.assertFalse(seal["labels_read"] or seal["query_gt_loaded"] or seal["formal_eligible"])
            for scene in result["scene_list"]:
                folder=out/"scenes"/scene; commit=p.read_json(folder/"commit.json")
                self.assertEqual(commit["query_sha256"],p.sha(folder/"query.npz")); self.assertEqual(commit["visits"],dict(min=1,max=2,fragments=2))
                with np.load(folder/"query.npz",allow_pickle=False) as f:
                    self.assertEqual(set(f.files),p.FIELDS); np.testing.assert_array_equal(f["point_id"],np.arange(4))
            self.assertFalse(any("segment" in str(path) for path in out.rglob("*")))

    def test_geometry_tamper_fails_before_source_and_after_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); plan=make_plan(root); args,patches,files=args_for(root,plan); out=root/"out"; out.mkdir()
            path=Path(plan["scenes"][0]["geometry"]["color"]["path"]); path.write_bytes(b"tampered")
            with mock.patch.multiple(p,**patches),mock.patch.object(p,"load_source") as load:
                with self.assertRaisesRegex(ValueError,"SHA mismatch"): p.execute(args,out,lambda *a,**k:None,lambda:None)
                load.assert_not_called()
            self.assertFalse((out/"cache_seal.json").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); plan=make_plan(root); args,patches,files=args_for(root,plan); out=root/"out"; out.mkdir(); fake=fake_runtime(plan,files["registration"])
            original=fake[0].extract_scene
            def tamper(scene,split):
                value=original(scene,split); Path(plan["scenes"][0]["geometry"]["normal"]["path"]).write_bytes(b"changed"); return value
            fake[0].extract_scene=tamper
            with mock.patch.multiple(p,**patches),mock.patch.object(p,"load_source",return_value=fake):
                with self.assertRaisesRegex(ValueError,"SHA mismatch"): p.execute(args,out,lambda *a,**k:None,lambda:None)
            self.assertFalse((out/"cache_seal.json").exists())

    def test_rng_or_model_mutation_fails_without_seal(self):
        for case in ("rng","model"):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); plan=make_plan(root); args,patches,files=args_for(root,plan); out=root/"out"; out.mkdir(); fake=fake_runtime(plan,files["registration"])
                if case=="rng": fake[2].state_snapshot.side_effect=[{"v":0},{"v":0},{"v":1}]
                else: fake[0].sha256_model=lambda:"changed"
                with mock.patch.multiple(p,**patches),mock.patch.object(p,"load_source",return_value=fake):
                    with self.assertRaisesRegex(ValueError,"changed"): p.execute(args,out,lambda *a,**k:None,lambda:None)
                self.assertFalse((out/"cache_seal.json").exists())

    def test_failure_and_final_write_deadline_never_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"
            argv=["--scene-plan",str(root/"plan"),"--scene-plan-sha256",p.PLAN_SHA,"--extractor",str(root/"extractor"),"--extractor-sha256",p.EXTRACTOR_SHA,
                  "--config",str(root/"config"),"--config-sha256",p.CONFIG_SHA,"--checkpoint",str(root/"checkpoint"),"--checkpoint-sha256",p.CHECKPOINT_SHA,
                  "--protocol",str(root/"protocol"),"--protocol-sha256","0"*64,"--worker-sha256","1"*64,"--out-dir",str(out)]
            with mock.patch.object(p,"execute",side_effect=ValueError("synthetic failure")),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(p.main(argv),1)
            self.assertEqual(p.read_json(out/"run.json")["status"],"failed"); self.assertFalse((out/"cache_seal.json").exists())
            with self.assertRaisesRegex(ValueError,"nonempty"): p.main(argv)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); argv[-1]=str(root/"out"); write=p.write_json
            def delayed(path,value,exclusive=False):
                if Path(path).name=="progress.json" and value.get("status")=="completed": time.sleep(.08)
                return write(path,value,exclusive)
            with mock.patch.object(p,"WALL",.04),mock.patch.object(p,"write_json",side_effect=delayed),mock.patch.object(p,"execute",return_value=dict(scene_count=12)),mock.patch.object(p.threading,"Thread"),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(argv),2)
            self.assertEqual(p.read_json(root/"out/run.json")["status"],"budget_exhausted")
            self.assertFalse(p.read_json(root/"out/run.json")["completed"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); argv[-1]=str(root/"out")
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('worker',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.WALL=.1; "
                  "p.execute=lambda *a:time.sleep(3); sys.exit(p.main(sys.argv[2:]))")
            result=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+argv,capture_output=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr.decode(errors="replace"))
            self.assertEqual(p.read_json(root/"out/run.json")["status"],"budget_exhausted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
