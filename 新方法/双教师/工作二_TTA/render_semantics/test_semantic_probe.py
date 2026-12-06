#!/usr/bin/env python3
"""N6-B CPU synthetic checks. Never import fixed external runtime or load weights."""
import ast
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
ROOT=Path(__file__).resolve().parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value

p=module("n6_semantic",ROOT/"run_semantic_probe.py")
prep=module("n6_prepare",ROOT/"prepare_yoloe_runtime.py")
np=p.np


def detections(masks,labels,conf):
    masks=np.asarray(masks,dtype=bool); k,h,w=masks.shape
    return dict(masks=masks,boxes=np.tile(np.array([[0,0,w,h]],dtype=np.float32),(k,1)),
                class_id=np.asarray(labels,dtype=np.int64),confidence=np.asarray(conf,dtype=np.float32),detection_index=np.arange(k))


def cli(root,out="out"):
    args=[]
    for key in ("render-dir","dev-dir","runtime-dir","dependency-dir"):
        args += ["--"+key,str(root/key)]
    for key in ("vocabulary","weight","text-weight"):
        args += ["--"+key,str(root/(key+"_dir")/key)]
    return args+["--out-dir",str(root/out),"--wall-seconds",".05"]


class SemanticTests(unittest.TestCase):
    def test_unique_point_evidence_confidence_ties_and_holes(self):
        owner=np.array([[0,0,1,-1],[2,2,3,-1]],dtype=np.int64); valid=owner>=0
        masks=np.zeros((3,2,4),dtype=bool)
        masks[0,0,:3]=True; masks[0,1,:2]=True
        masks[1,0,:]=True; masks[2,0,2]=True; masks[2,1,2:]=True
        det=detections(masks,[0,12,56],[.5,.8,.8])
        evidence=p.point_evidence(owner,valid,det,5)
        np.testing.assert_array_equal(evidence["external"],[12,12,0,56,-1])
        np.testing.assert_array_equal(evidence["winner"],[1,1,0,2,-1])
        np.testing.assert_array_equal(evidence["permuted"],[13,13,1,12,-1])
        np.testing.assert_array_equal(evidence["V"],[True,True,True,True,False])
        np.testing.assert_array_equal(evidence["confidence"][:2],[float(np.float32(.8))]*2)
        p.validate_point_evidence(evidence,owner,valid,det,5)
        bad=dict(evidence,confidence=evidence["confidence"].copy()); bad["confidence"][0]=.99
        with self.assertRaisesRegex(ValueError,"recomputed"):
            p.validate_point_evidence(bad,owner,valid,det,5)
        with self.assertRaisesRegex(ValueError,"identity"):
            p.point_evidence(owner,~valid,det,5)

    def test_zero_detection_and_label_cycles(self):
        det=detections(np.zeros((0,2,3),dtype=bool),[],[])
        owner=np.array([[0,1,-1],[2,2,-1]],dtype=np.int64)
        evidence=p.point_evidence(owner,owner>=0,det,4)
        self.assertFalse(evidence["C"].any()); self.assertEqual(int(evidence["V"].sum()),3)
        np.testing.assert_array_equal(evidence["external"],[-1]*4)
        np.testing.assert_array_equal(p.permute_labels(np.array([-1,0,11,12,55,56])),[-1,1,0,13,56,12])
        result=p.evaluate_domains(np.array([0,1,-1,0]),np.array([0,1,0,0]),evidence)
        self.assertEqual(result["decision"],"stop_N6_B")
        self.assertIsNone(result["domains"]["C"]["external"]["macro_accuracy"])
        self.assertEqual(result["domains"]["V"]["external"]["micro_accuracy"],0.)

    def test_detection_domain_and_threshold_validation(self):
        good=detections(np.ones((1,2,3),dtype=bool),[56],[.25]); p.validate_detections(good,2,3)
        for bad in (dict(good,class_id=np.array([57])),dict(good,confidence=np.array([.249])),
                    dict(good,detection_index=np.array([1])),dict(good,masks=np.ones((1,3,2),dtype=bool))):
            with self.assertRaises(ValueError): p.validate_detections(bad,2,3)

    def test_C_advantage_but_V_harm_stops_and_macro_present_classes(self):
        y=np.array([0,0,1,1,-1]); source=np.array([1,0,1,1,0])
        external=np.array([0,-1,-1,-1,-1],dtype=np.int16)
        e=dict(external=external,permuted=p.permute_labels(external),C=np.array([True,False,False,False,False]),V=np.array([True]*5))
        r=p.evaluate_domains(y,source,e)
        self.assertEqual(r["domains"]["C"]["external"]["present_base_classes"],[0])
        self.assertEqual(r["domains"]["C"]["external"]["macro_accuracy"],100.)
        self.assertEqual(r["domains"]["V"]["external"]["no_evidence_legal_points"],3)
        self.assertEqual(r["decision"],"stop_N6_B")
        self.assertFalse(r["gates"]["V_macro_not_below_source"])
        e.update(external=y.copy(),permuted=p.permute_labels(y),C=np.ones(5,dtype=bool))
        r=p.evaluate_domains(y,source,e)
        self.assertEqual(r["decision"],"continue_semantic_information_research_not_success")
        self.assertFalse(r["method_success"] or r["formal_eligible"] or r["unlock_locked_validation"])
        # One percentage point exactly is accepted, not a tunable post-hoc margin.
        y=np.zeros(100,dtype=np.int64); ext=y.copy(); src=y.copy(); src[0]=1
        r=p.evaluate_domains(y,src,dict(external=ext,permuted=p.permute_labels(ext),C=np.ones(100,dtype=bool),V=np.ones(100,dtype=bool)))
        self.assertEqual(r["gates"]["C_macro_gain_vs_best_source_or_permuted_pp"],1.)
        self.assertEqual(r["decision"],"continue_semantic_information_research_not_success")
        with self.assertRaisesRegex(ValueError,"base/ignore"):
            p.domain_metrics(np.array([12]),np.array([0]),np.array([True]))

    def test_exact_nine_artifacts_before_any_probability_or_GT_read(self):
        self.assertEqual(len(p.REQUIRED),9)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            whole={name:"a"*64 for name in p.REQUIRED}
            for missing in (None,*p.REQUIRED):
                mapping={} if missing is None else {k:v for k,v in whole.items() if k!=missing}
                p.write_json(out/"prediction_seal.json",dict(predictions_before_source_prob_and_GT=True,artifacts=mapping))
                with mock.patch.object(p,"load_npz",side_effect=AssertionError("forbidden read")) as reader:
                    with self.assertRaisesRegex(ValueError,"required artifact"):
                        p.evaluator(out,out,out)
                    reader.assert_not_called()

    def test_sealed_synthetic_end_to_end_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"; dev=root/"dev"; render=root/"render"
            out.mkdir(); render.mkdir(); (dev/"scenes"/p.SCENE).mkdir(parents=True); (dev/"evaluator").mkdir()
            owner=np.array([[0,0,1],[-1,2,3]],dtype=np.int64); valid=owner>=0
            p.save_npz(render/"render_arrays.npz",owner_id=owner,valid=valid)
            det=detections(np.array([[[1,1,0],[0,0,0]],[[0,0,1],[0,1,1]]],dtype=bool),[0,1],[.9,.8])
            evidence=p.point_evidence(owner,valid,det,5)
            target=np.array([0,1,1,1,-1]); probability=np.zeros((5,57),dtype=np.float32); probability[:,2]=1
            qpath=dev/"scenes"/p.SCENE/"query.npz"; p.save_npz(qpath,point_id=np.arange(5),prob=probability,feat=np.array(["forbidden"],dtype=object))
            tname=f"evaluator/targets_{p.SCENE}.npz"; p.save_npz(dev/tname,point_id=np.arange(5),target=target)
            commit=dict(files={"query.npz":p.sha(qpath)},evaluator_files={tname:p.sha(dev/tname)},base_counts=[1,3]+[0]*10)
            cp=dev/"scenes"/p.SCENE/"commit.json"; p.write_json(cp,commit); p.write_json(dev/"run.json",dict(status="fixture"))
            identity=dict(scene=p.SCENE,n_points=5,dev_run_sha256=p.sha(dev/"run.json"),scene_commit_sha256=p.sha(cp),query_sha256=p.sha(qpath),
                          target_sha256=p.sha(dev/tname),render_arrays_sha256=p.sha(render/"render_arrays.npz"))
            p.save_npz(out/"detector_outputs.npz",**det); p.save_npz(out/"point_evidence.npz",**evidence)
            p.save_npz(out/"text_embeddings.npz",embeddings=np.zeros((1,57,4),dtype=np.float32))
            p.write_json(out/"vocabulary.json",dict(synthetic=True)); p.write_json(out/"input_identity.json",identity)
            for name in ("runtime_identity.json","timings.json","model_state_before.json","model_state_after.json"):
                p.write_json(out/name,{"fixture":True})
            hashes={name:p.sha(out/name) for name in p.REQUIRED}
            p.write_json(out/"prediction_seal.json",dict(predictions_before_source_prob_and_GT=True,artifacts=hashes))
            seen=[]; load=p.load_npz
            def observed(path,keys=None):
                if path==qpath or path==dev/tname:
                    self.assertEqual(set(p.read_json(out/"prediction_seal.json")["artifacts"]),p.REQUIRED)
                    seen.append(str(path))
                return load(path,keys)
            with mock.patch.multiple(p,N_POINTS=5,VISIBLE_POINTS=4,DEV_SHA=p.sha(dev/"run.json"),ARRAYS_SHA=p.sha(render/"render_arrays.npz"),VOCAB_SHA=p.sha(out/"vocabulary.json")),mock.patch.object(p,"load_npz",side_effect=observed):
                result=p.evaluator(out,dev,render)
            self.assertEqual(len(seen),2)
            self.assertEqual(result["decision"],"continue_semantic_information_research_not_success")
            self.assertTrue(result["complete_identity_checks"])

    def test_four_runtime_patches_are_exact_and_do_not_execute_source(self):
        source=Path(os.environ.get("N6_TEST_SOURCE_DIR", str(ROOT.parent/"render_semantics_assets/yoloe_40cd_b584_v1/source_40cd_v1")))
        self.assertNotIn("ultralytics",sys.modules); self.assertNotIn("torch",sys.modules)
        for name,expected in prep.ORIGINAL.items():
            data=(source/name).read_bytes()
            self.assertEqual(prep.sha(source/name),expected)
            patched=prep.patch_source(name,data); tree=ast.parse(patched)
            if name=="ultralytics/utils/__init__.py":
                self.assertNotIn(b"torch.load = torch_load",patched)
                self.assertNotIn(b"torch.save = torch_save",patched)
            elif name=="ultralytics/nn/tasks.py":
                fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="torch_safe_load")
                calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="load"]
                self.assertEqual(len(calls),1)
                self.assertFalse(next(k.value.value for k in calls[0].keywords if k.arg=="weights_only"))
                self.assertFalse(any(isinstance(n,(ast.Try,ast.ImportFrom)) and getattr(n,"module","")=="ultralytics.utils.downloads" for n in ast.walk(fn)))
                fake=mock.Mock(); namespace={"torch":fake}
                exec(compile(ast.Module(body=[fn],type_ignores=[]),"trusted_loader_patch","exec"),namespace)
                with mock.patch.dict(os.environ,{"N6_YOLOE_PATH":""}):
                    with self.assertRaises(ValueError): namespace["torch_safe_load"]("unknown.pt")
                fake.load.assert_not_called()
            elif name.endswith("mobileclip/__init__.py"):
                self.assertIn(b"weights_only=True",patched); self.assertIn(b"strict=True",patched)
            with self.assertRaisesRegex(ValueError,"SHA"):
                prep.patch_source(name,data+b" ")
        self.assertNotIn("ultralytics",sys.modules); self.assertNotIn("torch",sys.modules)

    def test_private_settings_and_complete_file_inventory(self):
        for address in ("/tmp/local.socket", ("127.0.0.1", 0), ("::1", 80, 0, 0), ("localhost", 123)):
            self.assertTrue(p.local_socket_address(address))
        for address in (("8.8.8.8", 53), ("example.org", 443), ("0.0.0.0", 8080)):
            self.assertFalse(p.local_socket_address(address))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); config=root/"privateconfig"
            values=p.private_settings(config)
            self.assertEqual(values["settings_version"],"0.0.6")
            self.assertFalse(any(v for v in values.values() if isinstance(v,bool)))
            with self.assertRaisesRegex(ValueError,"empty"):
                p.private_settings(config)
            inventory={"settings.json":p.sha(config/"settings.json")}
            p.verify_files(config,inventory)
            (config/"extra.py").write_text("extra")
            with self.assertRaisesRegex(ValueError,"inventory"):
                p.verify_files(config,inventory)

    def test_budget_and_final_write_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=cli(root)
            code=("import importlib.util,sys,time; s=importlib.util.spec_from_file_location('sem',sys.argv[1]); "
                  "p=importlib.util.module_from_spec(s); s.loader.exec_module(p); p.execute=lambda *a:time.sleep(5); sys.exit(p.main(sys.argv[2:]))")
            done=subprocess.run([sys.executable,"-I","-B","-c",code,p.__file__]+args,capture_output=True,timeout=15)
            self.assertEqual(done.returncode,2,done.stderr.decode(errors="replace"))
            self.assertEqual(p.read_json(root/"out/run.json")["status"],"budget_exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=cli(root); write=p.write_json
            def delayed(path,value):
                if path.name=="progress.json" and value.get("status")=="completed": time.sleep(.08)
                write(path,value)
            with mock.patch.object(p,"execute",return_value=dict(decision="stop_N6_B")),mock.patch.object(p,"write_json",side_effect=delayed),mock.patch.object(p.threading,"Timer"),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(p.main(args),2)
            for name in ("run.json","progress.json","summary.json"):
                self.assertEqual(p.read_json(root/"out"/name)["status"],"budget_exhausted")


if __name__=="__main__":
    unittest.main(verbosity=2)
