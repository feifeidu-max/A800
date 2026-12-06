#!/usr/bin/env python3
"""N9 CPU synthetic IO/FPS tests. No real scan, label, model, or matching."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("n9_context", Path(__file__).with_name("extract_context.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
np = p.np


def geometry():
    coord = np.array([[0,0,0],[.1,0,0],[-.1,0,0],[0,.1,0],[0,-.1,0],
                      [0,0,.1],[0,0,-.1],[.1,0,0],[.3,0,0],[.6,0,0]], dtype=np.float32)
    normal = np.tile(np.array([0,0,2],dtype=np.float32), (len(coord),1))
    return coord, normal


def bank_for(coord, ids=(0,)):
    ids = np.array(ids,dtype=np.int64)
    return dict(scene=np.array(["scene0000_00"]*len(ids)),point_id=ids,coord=coord[ids].copy())


def args(root):
    return ["--bank",str(root/"bank.npz"),"--bank-manifest",str(root/"bank.json"),
            "--data-root",str(root/"data"),"--out-dir",str(root/"out")]


class ContextTests(unittest.TestCase):
    def test_radius_center_exact_unique_xyz_normals_and_padding(self):
        coord, normal = geometry()
        bank = bank_for(coord)
        rng = np.random.get_state()
        result = p.scene_context(coord,normal,bank,np.array([0]),lambda:None)
        count = int(result["valid_count"][0])
        ids = result["point_id"][0,:count]
        self.assertEqual(ids[0],0)
        self.assertEqual(result["status"].tolist(),[0])
        self.assertTrue(result["eligible"][0])
        self.assertEqual(count,7)
        self.assertEqual(result["candidate_count"].tolist(),[8])
        self.assertNotIn(7,ids)
        self.assertNotIn(8,ids)  # float32 .3 is slightly above the exact fixed float64 radius.
        np.testing.assert_array_equal(result["coord"][0,:count],coord[ids])
        np.testing.assert_array_equal(result["normal"][0,:count],normal[ids])
        self.assertTrue(np.all(result["point_id"][0,count:]==-1))
        self.assertTrue(np.all(result["coord"][0,count:]==0))
        self.assertTrue(np.all(result["normal"][0,count:]==0))
        self.assertEqual(len(np.unique(result["coord"][0,:count],axis=0)),count)
        self.assertTrue(np.array_equal(rng[1],np.random.get_state()[1]))

    def test_fps_matches_independent_greedy_ties_and_center_distance(self):
        coord,_ = geometry()
        xyz=coord.astype(np.float64)
        candidates=np.array([7,6,5,4,3,2,1,0])
        selected=p.fps(xyz,0,candidates)
        unique={tuple(xyz[i]):i for i in sorted(candidates,reverse=True) if not np.array_equal(xyz[i],xyz[0])}
        remaining=set(unique.values())
        reference=[]
        while remaining and len(reference)<32:
            pick=min(remaining,key=lambda i:(-min(float(np.sum((xyz[i]-xyz[j])**2)) for j in [0]+reference),i))
            reference.append(pick);remaining.remove(pick)
        np.testing.assert_array_equal(selected,reference)
        self.assertEqual(selected[0],1)
        self.assertNotIn(7,selected)
        ring=np.column_stack([np.linspace(.01,.29,100),np.zeros(100),np.zeros(100)])
        xyz=np.vstack([np.zeros((1,3)),ring])
        self.assertEqual(len(p.fps(xyz,0,np.arange(101))),32)
        self.assertEqual(p.fps(xyz,0,np.arange(101))[0],100)

    def test_candidate_budget_abstains_without_fps_or_truncation(self):
        coord=np.zeros((8193,3),dtype=np.float32)
        normal=np.ones_like(coord)
        with mock.patch.object(p,"fps",side_effect=AssertionError("must not truncate/FPS")):
            result=p.scene_context(coord,normal,bank_for(coord),np.array([0]),lambda:None)
        self.assertEqual(result["candidate_count"].tolist(),[8193])
        self.assertEqual(result["status"].tolist(),[1])
        self.assertEqual(result["valid_count"].tolist(),[1])
        self.assertFalse(result["eligible"][0])
        self.assertTrue(np.all(result["point_id"][0,1:]==-1))

    def test_insufficient_zero_normal_nonfinite_and_center_bytes(self):
        coord,normal=geometry()
        part=p.scene_context(coord[:4],normal[:4],bank_for(coord[:4]),np.array([0]),lambda:None)
        self.assertEqual(part["status"].tolist(),[2])
        changed=normal.copy();changed[0]=0
        part=p.scene_context(coord,changed,bank_for(coord),np.array([0]),lambda:None)
        self.assertEqual(part["status"].tolist(),[3])
        for key in ("coord","normal"):
            values=dict(coord=coord.copy(),normal=normal.copy())
            values[key][-1,0]=np.nan
            with self.assertRaisesRegex(ValueError,"invalid raw"):
                p.scene_context(values["coord"],values["normal"],bank_for(coord),np.array([0]),lambda:None)
        bank=bank_for(coord);bank["coord"][0,0]=-0.0
        with self.assertRaisesRegex(ValueError,"coord bytes"):
            p.scene_context(coord,normal,bank,np.array([0]),lambda:None)

    def test_reads_bank_identity_only_and_complete_synthetic_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/"data";out=root/"out";out.mkdir()
            coord,normal=geometry();bank=bank_for(coord)
            source=root/"bank.npz";manifest=root/"bank.json"
            np.savez(source,**bank,label=np.array([object()],dtype=object),feat=np.array([object()],dtype=object),patch=np.array([object()],dtype=object))
            meta=dict(status="completed",control_nodes=1,control_memory_sha256=p.sha(source),memory_scenes=["scene0000_00"],
                      scene_records=[dict(scene="scene0000_00",checks=dict(raw_points=len(coord)))])
            p.write_json(manifest,meta)
            folder=data/"train/scene0000_00";folder.mkdir(parents=True)
            np.save(folder/"coord.npy",coord);np.save(folder/"normal.npy",normal)
            # Forbidden files are deliberately invalid; they must never be opened.
            (folder/"segment200.npy").write_bytes(b"FORBIDDEN")
            (folder/"color.npy").write_bytes(b"FORBIDDEN")
            with mock.patch.multiple(p,BANK_SHA=p.sha(source),MANIFEST_SHA=p.sha(manifest),POINTS=1,SCANS=1,ROOMS=1):
                result=p.execute(source,manifest,data,out,lambda:None,lambda value:None)
            self.assertTrue(result["completed"])
            seal=p.read_json(out/"context_seal.json")
            self.assertEqual(seal["schema_version"],1)
            self.assertEqual(set(seal["files"]),{"patches.npz","input_identity.json","scenes/scene0000_00/context_rows.npz","scenes/scene0000_00/commit.json"})
            for name,digest in seal["files"].items(): self.assertEqual(p.sha(out/name),digest)
            identity=p.read_json(out/"input_identity.json")
            self.assertIn("not_bound_by_old_manifest",identity["geometry_provenance"])
            self.assertFalse(identity["labels_read"] or identity["rgb_read"])
            with np.load(out/"patches.npz",allow_pickle=False) as archive:
                self.assertEqual(archive["coord"].shape,(1,33,3))
                np.testing.assert_array_equal(archive["center_point_id"],[0])
            self.assertNotIn("torch",sys.modules)

    def test_failure_preserves_scene_and_nonempty_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def failed(bank,manifest,data,out,check,publish):
                folder=out/"scenes/scene0000_00";folder.mkdir(parents=True)
                p.write_json(folder/"commit.json",dict(status="committed"))
                raise ValueError("fixture read failure")
            with mock.patch.object(p,"execute",side_effect=failed):
                self.assertEqual(p.main(args(root)),1)
            self.assertTrue((root/"out/scenes/scene0000_00/commit.json").exists())
            self.assertFalse((root/"out/context_seal.json").exists())
            for name in ("manifest.json","run.json","progress.json"):
                state=p.read_json(root/"out"/name)
                self.assertEqual(state["status"],"failed")
                self.assertFalse(state["completed"])
            with self.assertRaisesRegex(ValueError,"nonempty"):p.main(args(root))

    def test_failed_terminal_attempts_all_three_state_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write=p.write_json;attempted=[]
            def broken(path,value):
                if value.get("status")=="failed":
                    attempted.append(Path(path).name)
                    if Path(path).name=="manifest.json":raise OSError("fixture terminal write failure")
                write(path,value)
            with mock.patch.object(p,"execute",side_effect=ValueError("fixture")),mock.patch.object(p,"write_json",side_effect=broken):
                with self.assertRaisesRegex(OSError,"terminal write"):
                    p.main(args(root))
            self.assertEqual(attempted,["manifest.json","run.json","progress.json"])
            self.assertEqual(p.read_json(root/"out/progress.json")["status"],"failed")
            self.assertEqual(p.read_json(root/"out/progress.json")["total_scenes"],237)

    def test_final_write_deadline_and_worker_watchdog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write=p.write_json
            def delayed(path,value):
                if Path(path).name=="progress.json" and value.get("completed"):time.sleep(.08)
                write(path,value)
            with mock.patch.object(p,"WALL_SECONDS",.05),mock.patch.object(p.threading,"Timer"),mock.patch.object(p,"execute",return_value=dict(status="completed",completed=True)),mock.patch.object(p,"write_json",side_effect=delayed):
                self.assertEqual(p.main(args(root)),2)
            self.assertEqual(p.read_json(root/"out/manifest.json")["status"],"budget_exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            code="import importlib.util,sys,time; s=importlib.util.spec_from_file_location(\"ctx\",sys.argv[1]); p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.WALL_SECONDS=.05; p.execute=lambda *a:time.sleep(5); sys.exit(p.main(sys.argv[2:]))"
            done=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+args(root),capture_output=True,timeout=10)
            self.assertEqual(done.returncode,2,done.stderr.decode(errors="replace"))
            self.assertEqual(p.read_json(root/"out/manifest.json")["status"],"budget_exhausted")


if __name__=="__main__":
    unittest.main(verbosity=2)
