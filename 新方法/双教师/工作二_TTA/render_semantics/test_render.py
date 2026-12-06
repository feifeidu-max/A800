#!/usr/bin/env python3
"""Small synthetic N6-A tests only; no real scene, old images, labels, or GPU."""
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
spec = importlib.util.spec_from_file_location("n6_render", Path(__file__).with_name("render_preflight.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np = p.np


def fixture(root):
    dev, data, out, pose = root/"dev", root/"data", root/"out", root/"pose"/"00000.txt"
    scene_dir = dev/"scenes"/p.SCENE; scene_dir.mkdir(parents=True)
    geo = data/"train"/p.SCENE; geo.mkdir(parents=True)
    pose.parent.mkdir(); np.savetxt(pose, np.eye(4))
    coord = np.array([[0,0,1],[0,0,2],[.1,0,1],[0,.1,1],[0,0,-1],[0,0,.05]], dtype=np.float32)
    color = np.arange(18, dtype=np.uint8).reshape(6,3)
    np.save(geo/"coord.npy", coord); np.save(geo/"color.npy", color)
    # Object-array sentinels raise if any forbidden query member is decompressed.
    np.savez(scene_dir/"query.npz", coord=coord, point_id=np.arange(6),
             prob=np.array(["FORBIDDEN PROB"], dtype=object), feat=np.array(["FORBIDDEN FEAT"], dtype=object))
    commit = dict(status="committed", scene=p.SCENE, identity_sha256="fixture_identity", n_points=6,
                  files={"query.npz":p.sha(scene_dir/"query.npz")})
    p.write_json(scene_dir/"commit.json",commit)
    run = dict(status="completed", identity=dict(partition="development",split="train",
               query_input_sha256={str(geo/k).replace(os.sep,"/"):p.sha(geo/k) for k in ("coord.npy","color.npy")}),
               identity_sha256="fixture_identity",scene_commit_sha256={p.SCENE:p.sha(scene_dir/"commit.json")})
    p.write_json(dev/"run.json",run)
    (dev/"evaluator").mkdir(); (dev/"evaluator"/"targets_scene0392_00.npz").write_text("FORBIDDEN GT")
    args=["--dev-dir",str(dev),"--data-root",str(data),"--pose",str(pose),"--out-dir",str(out),"--wall-seconds","10"]
    return args,dev,data,pose,out,coord,color


class RenderTests(unittest.TestCase):
    def test_front_back_exact_ties_and_independent_reference(self):
        k=np.array([[1.,0,2.],[0,1.,2.],[0,0,1.]])
        coord=np.array([[0,0,2.],[0,0,1.],[0,0,1.],[0,0,-1.],[0,0,.05]])
        color=np.array([[10,0,0],[0,20,0],[0,0,30],[40,0,0],[50,0,0]],dtype=np.uint8)
        projected,stats=p.project(coord,np.eye(4),k,5,5,.1)
        np.testing.assert_array_equal(projected["point_id"],[0,1,2])
        image=p.rasterize_sort(projected,color,5,5)
        self.assertEqual(int(image["valid"].sum()),9)
        np.testing.assert_array_equal(image["owner_id"][image["valid"]],np.full(9,1))
        np.testing.assert_array_equal(image["rgb"][image["valid"]],np.tile(color[1],(9,1)))
        result=p.verify_render(image,coord,color,np.eye(4),k,5,5,.1,projected)
        self.assertEqual(result["unique_visible_points"],1)
        self.assertTrue(np.isposinf(image["depth"][~image["valid"]]).all())
        # No epsilon: one ULP closer wins even though it has a larger original ID.
        coord[2,2]=np.nextafter(1.,0.)
        projected,_=p.project(coord,np.eye(4),k,5,5,.1)
        image=p.rasterize_sort(projected,color,5,5)
        np.testing.assert_array_equal(image["owner_id"][image["valid"]],np.full(9,2))
        p.verify_render(image,coord,color,np.eye(4),k,5,5,.1,projected)

    def test_near_halfpixel_bounds_rounding_and_edge_footprint(self):
        k=np.eye(3)
        coords=np.array([[-.5,0,1],[np.nextafter(-.5,-np.inf),0,1],[3.5,0,1],[np.nextafter(3.5,-np.inf),0,1],
                         [0,-.5,1],[0,2.5,1],[0,0,.1],[0,0,np.nextafter(.1,0.)],[.5,0,1]])
        projected,_=p.project(coords,np.eye(4),k,4,3,.1)
        np.testing.assert_array_equal(projected["point_id"],[0,3,4,6,8])
        np.testing.assert_array_equal(projected["x"],[0,3,0,0,1])
        color=np.array([[17,31,99]],dtype=np.uint8)
        projected,_=p.project(np.array([[0.,0,1]]),np.eye(4),k,4,3,.1)
        image=p.rasterize_sort(projected,color,4,3)
        self.assertEqual(int(image["valid"].sum()),4)
        np.testing.assert_array_equal(np.argwhere(image["valid"]),[[0,0],[0,1],[1,0],[1,1]])
        p.verify_render(image,np.array([[0.,0,1]]),color,np.eye(4),k,4,3,.1,projected)

    def test_empty_view_never_promotes_inf_to_valid(self):
        coords=np.array([[0.,0,-1],[0,0,.01]])
        color=np.zeros((2,3),dtype=np.uint8)
        projected,_=p.project(coords,np.eye(4),np.eye(3),4,3,.1)
        arrays=p.rasterize_sort(projected,color,4,3)
        owner,depth=p.reference_zbuffer(projected,4,3)
        np.testing.assert_array_equal(owner,np.full((3,4),-1))
        self.assertTrue(np.isposinf(depth).all()); self.assertFalse(arrays["valid"].any())
        with self.assertRaisesRegex(ValueError,"blocked"):
            p.verify_render(arrays,coords,color,np.eye(4),np.eye(3),4,3,.1,projected)

    def test_random_scatter_reference_and_owner_corruption(self):
        rng=np.random.RandomState(61)
        coord=rng.normal(size=(300,3)); coord[:,2]=rng.uniform(.05,3,size=300)
        color=rng.randint(0,256,size=(300,3)).astype(np.uint8)
        k=np.array([[8.,0,7.5],[0,8.,5.5],[0,0,1.]])
        projected,_=p.project(coord,np.eye(4),k,16,12,.1)
        arrays=p.rasterize_sort(projected,color,16,12)
        p.verify_render(arrays,coord,color,np.eye(4),k,16,12,.1,projected)
        pixel=tuple(np.argwhere(arrays["valid"])[0])
        wrong={key:value.copy() for key,value in arrays.items()}; wrong["rgb"][pixel]=[0,0,0]
        with self.assertRaisesRegex(ValueError,"RGB"):
            p.verify_render(wrong,coord,color,np.eye(4),k,16,12,.1,projected)
        wrong={key:value.copy() for key,value in arrays.items()}; wrong["owner_id"][pixel]=len(coord)
        with self.assertRaisesRegex(ValueError,"range"):
            p.verify_render(wrong,coord,color,np.eye(4),k,16,12,.1,projected)
        # Move an otherwise coherent owner/depth/color tuple outside its 3x3 footprint.
        valid_pixels=np.argwhere(arrays["valid"])
        a,b=tuple(valid_pixels[0]),tuple(valid_pixels[-1])
        wrong={key:value.copy() for key,value in arrays.items()}
        for key in ("rgb","owner_id","depth"):
            wrong[key][b]=arrays[key][a]
        with self.assertRaisesRegex(ValueError,"footprint"):
            p.verify_render(wrong,coord,color,np.eye(4),k,16,12,.1,projected)

    def test_identity_camera_and_no_matrix_repair(self):
        coord=np.array([[0,0,1],[1,1,1]],dtype=np.float32); color=np.zeros((2,3),dtype=np.uint8)
        query=dict(coord=coord.copy(),point_id=np.arange(2))
        p.validate_identity(coord,color,query,2)
        with self.assertRaisesRegex(ValueError,"arange"):
            p.validate_identity(coord,color,dict(query,point_id=np.array([1,0])),2)
        changed=coord.copy(); changed[0,0]=-0.
        with self.assertRaisesRegex(ValueError,"bitwise"):
            p.validate_identity(coord,color,dict(query,coord=changed),2)
        with self.assertRaisesRegex(ValueError,"uint8"):
            p.validate_identity(coord,color.astype(float),query,2)
        t=np.eye(4); t[:3,3]=[4,3,1]
        inverse,checks=p.validate_camera(t)
        np.testing.assert_allclose(p.camera_coordinates(np.array([[4,3,2.]]),inverse),[[0,0,1]])
        bad=t.copy(); bad[0,0]=2
        with self.assertRaisesRegex(ValueError,"orthogonal"):
            p.validate_camera(bad)
        bad=t.copy(); bad[3,0]=.1
        with self.assertRaisesRegex(ValueError,"last row"):
            p.validate_camera(bad)
        self.assertEqual(checks["rotation_orthogonality_max_abs"],0.)

    def test_synthetic_full_io_without_forbidden_members_and_nooverwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            args,dev,data,pose,out,coord,color=fixture(Path(tmp))
            with mock.patch.multiple(p,DEV_SHA=p.sha(dev/"run.json"),POSE_SHA=p.sha(pose),N_POINTS=len(coord)),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(args),0)
            manifest=p.read_json(out/"manifest.json")
            self.assertEqual(manifest["status"],"completed")
            self.assertTrue(manifest["geometry_preflight_passed"])
            for key in ("method_success","formal_eligible","model_executed","gpu_used","GT_read","prob_feat_read","old_RGB_depth_mask_read"):
                self.assertFalse(manifest[key])
            self.assertEqual(manifest["input_sha256_before"],manifest["input_sha256_after"])
            self.assertEqual(manifest["readability_status"],"not_assessed; one observation by coordinator, no camera tuning")
            with np.load(out/"render_arrays.npz",allow_pickle=False) as f:
                self.assertEqual(set(f.files),{"rgb","owner_id","depth","valid"})
                np.testing.assert_array_equal(f["rgb"][f["valid"]],color[f["owner_id"][f["valid"]]])
            for name,digest in manifest["artifact_sha256"].items():
                self.assertEqual(p.sha(out/name),digest)
            with self.assertRaisesRegex(ValueError,"nonempty"):
                p.main(args)

    def test_post_input_hash_detects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args,dev,data,pose,out,coord,color=fixture(Path(tmp))
            original=p.rasterize_sort
            def mutated(*a):
                result=original(*a)
                with pose.open("ab") as f: f.write(b" ")
                return result
            with mock.patch.multiple(p,DEV_SHA=p.sha(dev/"run.json"),POSE_SHA=p.sha(pose),N_POINTS=len(coord)),mock.patch.object(p,"rasterize_sort",side_effect=mutated),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(args),1)
            manifest=p.read_json(out/"manifest.json")
            self.assertEqual(manifest["status"],"failed")
            self.assertIn("input changed",manifest["error"])

    def test_final_write_deadline_rejects_late_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"
            args=["--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),"--pose",str(root/"pose"/"00000.txt"),"--out-dir",str(out),"--wall-seconds",".05"]
            write=p.write_json
            def slow_final(path,value):
                if path.name=="progress.json" and value.get("status")=="completed": time.sleep(.08)
                write(path,value)
            with mock.patch.object(p,"execute",return_value=dict(status="completed",geometry_preflight_passed=True)),mock.patch.object(p,"write_json",side_effect=slow_final),mock.patch.object(p.threading,"Timer"),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(args),2)
            for name in ("manifest.json","run.json","progress.json"):
                self.assertEqual(p.read_json(out/name)["status"],"budget_exhausted")

    def test_worker_budget_and_cpu_only(self):
        self.assertNotIn("torch",sys.modules)
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            self.assertEqual(os.environ[key],"4")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('render',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a:time.sleep(5); sys.exit(p.main(sys.argv[2:]))")
            args=[sys.executable,"-I","-B","-c",code,p.__file__,"--dev-dir",str(root/"dev"),"--data-root",str(root/"data"),
                  "--pose",str(root/"pose"/"00000.txt"),"--out-dir",str(out),"--wall-seconds",".05"]
            done=subprocess.run(args,capture_output=True,timeout=15)
            self.assertEqual(done.returncode,2,done.stderr.decode(errors="replace"))
            for name in ("manifest.json","run.json","progress.json"):
                state=p.read_json(out/name)
                self.assertEqual(state["status"],"budget_exhausted")
                self.assertFalse(state["completed"])


if __name__=="__main__":
    unittest.main(verbosity=2)
