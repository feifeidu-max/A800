"""N21 CPU-only synthetic tests; callers supply the real self-written N16 module."""
import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

parser=argparse.ArgumentParser(); parser.add_argument("--operators",required=True); parser.add_argument("--base-operators",required=True)
args,remaining=parser.parse_known_args()
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); result=importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result
op=module(args.operators,"n21_synthetic_operators"); base=module(args.base_operators,"n21_real_n16_reference")
torch.set_num_threads(4); torch.set_num_interop_threads(1)


def sample(singleton=False):
    rng=np.random.default_rng(713); centers=rng.normal(size=(57,256)); x=[]; y=[]; rooms=[]
    for c in range(57):
        for r in range(8):
            x.append(centers[c]+rng.normal(size=256)*.1); y.append(c)
            rooms.append("room%d"%(0 if singleton and c==0 else r))
    x=np.asarray(x); y=np.asarray(y,np.int64); rooms=np.asarray(rooms); rows=np.arange(len(x),dtype=np.int64)*5+17
    p=rng.random((len(x),57)); p/=p.sum(1,keepdims=True); order=rng.permutation(len(x))
    return x[order],p[order],y[order],rooms[order],rows[order]


def head():
    rng=np.random.default_rng(14); h=dict(base_proto=rng.normal(size=(12,256)),novel_proto=rng.normal(size=(45,256)))
    for prefix in ("classifier","classifier_n"):
        h[prefix+".0.weight"]=np.eye(256); h[prefix+".2.weight"]=np.eye(256)
        h[prefix+".4.weight"]=rng.normal(size=(1,256))*.2
    return base.prepare_head(h)


class TripletTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.p,cls.y,cls.room,cls.rows=sample(); cls.h=head()
        cls.trip=op.prepare_triplets(cls.x,cls.y,cls.room,cls.rows)

    def test01_trueE_single_room_exclusion_weights_CE_complete(self):
        x,p,y,room,rows=sample(singleton=True); trip=op.prepare_triplets(x,y,room,rows)
        self.assertEqual(trip["excluded_classes"].tolist(),[0]); self.assertEqual(len(trip["eligible_classes"]),56)
        self.assertFalse(np.any(y[trip["anchor_index"]]==0))
        np.testing.assert_allclose(np.bincount(y[trip["anchor_index"]],weights=trip["metric_weight"],minlength=57)[1:],np.full(56,1/56),atol=1e-16)
        np.testing.assert_allclose(np.bincount(y,weights=base.training_weights(y,room),minlength=57),np.full(57,1/57),atol=1e-16)
        np.testing.assert_array_equal(trip["anchor_row"],np.sort(trip["anchor_row"]))

    def test02_nearest_rule_independent_direct_distance(self):
        t=self.trip; unit=self.x/np.linalg.norm(self.x,axis=1,keepdims=True)
        for branch in op.BRANCHES[1:]:
            used=t["shuffled_label"] if branch=="triplet_rowshuffle" else self.y
            for ai,pi,ni in zip(t[branch+"_anchor_index"][:35],t[branch+"_positive_index"][:35],t[branch+"_negative_index"][:35]):
                allow=np.arange(len(unit))!=ai
                if branch!="triplet_allroom": allow &= self.room!=self.room[ai]
                distance=np.square(unit-unit[ai]).sum(1)
                for selected,same in ((pi,True),(ni,False)):
                    eligible=allow&((used==used[ai]) if same else (used!=used[ai])); candidates=np.flatnonzero(eligible)
                    expected=min(candidates,key=lambda i:(float(distance[i]),int(self.rows[i])))
                    self.assertEqual(int(selected),int(expected))
        for branch in op.BRANCHES[1:]:
            for key in ("anchor","positive","negative"):
                np.testing.assert_array_equal(t[branch+"_"+key+"_row"],self.rows[t[branch+"_"+key+"_index"]])

    def test03_exact_tie_row_order_chunk_and_input_shuffle(self):
        unit=np.zeros((8,256)); unit[:,0]=1; labels=np.array([0,0,1,1,0,0,1,1]); rooms=np.array(["a","b","a","b","c","d","c","d"])
        anchors=np.arange(8); shuffled=labels.copy()
        one=op._nearest_three(unit,labels,rooms,anchors,shuffled,block_size=1)
        all_=op._nearest_three(unit,labels,rooms,anchors,shuffled,block_size=128)
        for b in one:
            np.testing.assert_array_equal(one[b][0],all_[b][0]); np.testing.assert_array_equal(one[b][1],all_[b][1])
        self.assertEqual(int(one["triplet_crossroom"][0][0]),1); self.assertEqual(int(one["triplet_crossroom"][1][0]),3)
        order=np.arange(len(self.x))[::-1]; other=op.prepare_triplets(self.x[order],self.y[order],self.room[order],self.rows[order])
        for b in op.BRANCHES[1:]:
            for key in ("anchor","positive","negative"): np.testing.assert_array_equal(self.trip[b+"_"+key+"_row"],other[b+"_"+key+"_row"])

    def test04_row_label_shuffle_not_global_relabel_and_equivariance(self):
        t=self.trip; order=np.argsort(self.rows); expected=np.random.Generator(np.random.PCG64(20261107)).permutation(self.y[order])
        np.testing.assert_array_equal(t["shuffled_label"][order],expected)
        self.assertGreater(np.count_nonzero(t["shuffled_label"]!=self.y),len(self.y)//2)
        ai=t["triplet_rowshuffle_anchor_index"]; pi=t["triplet_rowshuffle_positive_index"]
        self.assertGreater(np.count_nonzero(self.y[ai]!=self.y[pi]),len(ai)//2)
        perm=np.random.default_rng(42).permutation(57); relabel=op.prepare_triplets(self.x,perm[self.y],self.room,self.rows)
        for b in op.BRANCHES[1:]:
            for key in ("anchor","positive","negative"): np.testing.assert_array_equal(t[b+"_"+key+"_row"],relabel[b+"_"+key+"_row"])
        np.testing.assert_array_equal(t["metric_weight"],relabel["metric_weight"])

    def test05_zero_norm_missingE_and_broken_pseudolabel_fail(self):
        bad=self.x.copy(); bad[0]=0
        with self.assertRaisesRegex(ValueError,"zero-norm"): op.prepare_triplets(bad,self.y,self.room,self.rows)
        with self.assertRaisesRegex(ValueError,"eligible"): op.prepare_triplets(self.x,self.y,np.full(len(self.y),"one"),self.rows)
        mask=np.ones(len(self.y),bool); mask[(self.y==0)&(self.room!="room0")]=False
        with self.assertRaisesRegex(ValueError,"candidate"):
            op.prepare_triplets(self.x[mask],self.y[mask],self.room[mask],self.rows[mask])
        with self.assertRaisesRegex(ValueError,"zero-norm"): op.unit_rows(torch.zeros((2,256),dtype=torch.float64))

    def test06_triplet_unsquared_eps_loss_gradient(self):
        rng=np.random.default_rng(33); raw=torch.tensor(rng.normal(size=(8,256)),dtype=torch.float64,requires_grad=True)
        r=op.unit_rows(raw); loss=torch.nn.functional.triplet_margin_loss(r[:2],r[2:4],r[4:6],margin=1,p=2,eps=1e-6,swap=False,reduction="none")
        manual=(torch.linalg.vector_norm(r[:2]-r[2:4]+1e-6,dim=1)-torch.linalg.vector_norm(r[:2]-r[4:6]+1e-6,dim=1)+1).clamp_min(0)
        self.assertTrue(torch.allclose(loss,manual,atol=1e-14,rtol=1e-14)); loss.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all()); self.assertGreater(float(raw.grad.norm()),0)

    def test07_two_seeds_CE_frozen_reference_full_trace_parity(self):
        for seed in (42,43):
            ref=base.fit_one(self.x,self.p,self.y,self.room,self.h,"unconstrained",seed,device="cpu")
            actual=op.fit_one(self.x,self.p,self.y,self.room,self.rows,self.h,"ce_only",seed,base,self.trip,device="cpu")
            for key in ("A","mu","s","U","P","head_order"):
                np.testing.assert_allclose(actual["state"][key],ref["state"][key],atol=1e-10,rtol=0)
            for step in range(201):
                for key,value in ref["trace"][step].items(): self.assertAlmostEqual(float(actual["trace"][step][key]),float(value),places=10)
            pred=op.predict(self.x[:11],self.p[:11],actual["state"],self.h,base)
            np.testing.assert_allclose(pred["prob"],base.predict(self.x[:11],self.p[:11],ref["state"],self.h)["prob"],atol=1e-10,rtol=0)
            self.assertEqual(actual["diagnostics"]["updates"],200)

    def test08_metric_arms_200_updates_predict_chunks_zero_and_npz(self):
        last=None
        for seed in (42,43):
            for branch in op.BRANCHES[1:]:
                result=op.fit_one(self.x,self.p,self.y,self.room,self.rows,self.h,branch,seed,base,self.trip,device="cpu")
                self.assertEqual([r["step"] for r in result["trace"]],list(range(201)))
                self.assertTrue(all(np.isfinite(v) for r in result["trace"] for v in r.values()))
                self.assertGreaterEqual(result["trace"][0]["triplet"],0.); self.assertEqual(result["trace"][0]["a_norm"],0.)
                self.assertEqual(result["state"]["A"].dtype,np.float64); last=result["state"]
        full=op.predict(self.x[:13],self.p[:13],last,self.h,base)["prob"]
        chunks=np.concatenate([op.predict(self.x[i:i+1],self.p[i:i+1],last,self.h,base)["prob"] for i in range(13)])
        np.testing.assert_allclose(chunks,full,atol=1e-10,rtol=0)
        rev=op.predict(self.x[:13][::-1].copy(),self.p[:13][::-1].copy(),last,self.h,base)["prob"]
        np.testing.assert_allclose(rev[::-1],full,atol=1e-10,rtol=0)
        zero={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in last.items()}; zero["A"][:]=0
        p=self.p[:13].copy(); p[:,4]=0; p/=p.sum(1,keepdims=True); p*=1+1e-7
        output=op.predict(self.x[:13],p,zero,self.h,base)
        self.assertEqual(output["prob"].tobytes(),p.tobytes()); self.assertTrue(output["zero_anchor_exact"])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"state.npz"; np.savez(path,**last)
            with np.load(path,allow_pickle=False) as z: restored={k:z[k] for k in z.files}
            np.testing.assert_allclose(op.predict(self.x[:13],self.p[:13],restored,self.h,base)["prob"],full,atol=1e-12,rtol=1e-12)


if __name__=="__main__": unittest.main(argv=[__file__]+remaining,verbosity=2)
