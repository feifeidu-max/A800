"""CPU synthetic N18 checks; no model, real support, GPU, or deployment."""
import argparse
import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

parser=argparse.ArgumentParser(); parser.add_argument("--operators",required=True)
args,remaining=parser.parse_known_args()
spec=importlib.util.spec_from_file_location("n18_synthetic_operators",args.operators)
op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)
torch.set_num_threads(4); torch.set_num_interop_threads(1)


def sample(singleton=False):
    rng=np.random.default_rng(731); centers=rng.normal(size=(57,256)); x=[]; y=[]; room=[]
    for c in range(57):
        for r in range(3 if singleton else 2):
            if singleton and c==0 and r>0: continue
            for k in range(1+r if singleton else 1):
                x.append(centers[c]+rng.normal(size=256)*.04); y.append(c); room.append("room%d"%r)
    x=np.asarray(x); y=np.asarray(y,np.int64); room=np.asarray(room); rows=np.arange(len(y),dtype=np.int64)*7+31
    p0=rng.random((len(y),57)); p0/=p0.sum(1,keepdims=True)
    order=rng.permutation(len(y))
    return x[order],p0[order],y[order],room[order],rows[order]


def initial(data,branch="relation_main",seed=42,alpha=.3):
    state={k:v.detach().numpy().copy() for k,v in op.init_parameters(seed).items()}; state["alpha"]=np.asarray(alpha)
    state.update(mu=data["mu"].copy(),s=data["s"].copy(),branch=branch,seed=seed,device="cpu")
    state.update({k:data[k].copy() for k in op.TOKEN_KEYS})
    return state


class ConditionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args=sample(); cls.data=op.prepare_fold(*cls.args)
        cls.query=cls.args[0][:7]; cls.p0=cls.args[1][:7]

    def test01_whole_room_eligibility_and_singleton_context(self):
        args=sample(singleton=True); data=op.prepare_fold(*args)
        self.assertEqual(data["eligible_room_index"].tolist(),[1,2]); self.assertEqual(data["excluded_room_index"].tolist(),[0])
        np.testing.assert_array_equal(data["eligible_classes"],np.arange(1,57))
        np.testing.assert_allclose(data["mu"],args[0].mean(0),atol=2e-16)
        self.assertAlmostEqual(float(data["s"]),np.sqrt(np.mean((args[0]-args[0].mean(0))**2)))
        for slot,ordinal in enumerate(data["eligible_room_index"]):
            qi=data["query_index"][data["query_offsets"][slot]:data["query_offsets"][slot+1]]
            ci=data["context_token_index"][data["context_token_offsets"][slot]:data["context_token_offsets"][slot+1]]
            self.assertTrue(np.all(data["room"][qi]==data["room_names"][ordinal]))
            self.assertTrue(np.all(data["token_room"][ci]!=data["room_names"][ordinal]))
            np.testing.assert_array_equal(np.unique(data["token_label"][ci]),np.arange(57))
            member=[]
            for ti in ci: member.extend(data["token_member_rows"][data["token_member_offsets"][ti]:data["token_member_offsets"][ti+1]])
            self.assertFalse(set(data["row"][qi])&set(member))
        self.assertEqual(data["query_weight"][data["label"]==0].sum(),0.)
        self.assertEqual(list(inspect.signature(op.prepare_fold).parameters),["feat_train","p0_train","label_train","rooms_train","row_train"])

    def test02_weights_schedule_and_target_zero_scope(self):
        args=sample(singleton=True); d=op.prepare_fold(*args)
        mass=np.bincount(d["label"],weights=d["query_weight"],minlength=57)
        np.testing.assert_allclose(mass[1:],np.full(56,1/56),atol=1e-16); self.assertEqual(mass[0],0.)
        for c in range(1,57):
            for r in ("room1","room2"):
                self.assertAlmostEqual(d["query_weight"][(d["label"]==c)&(d["room"]==r)].sum(),1/(56*2))
        schedule=op.make_schedule(d,42); self.assertEqual(len(schedule),256)
        rng=np.random.Generator(np.random.PCG64(42)); expected=[]
        while len(expected)<256: expected.extend(rng.permutation([1,2]).tolist())
        np.testing.assert_array_equal(schedule,expected[:256]); self.assertFalse(np.array_equal(schedule,op.make_schedule(d,43)))
        bad=list(args); bad[1]=bad[1].copy(); index=np.flatnonzero(args[3]=="room0")[0]; bad[1][index,args[2][index]]=0; bad[1][index]/=bad[1][index].sum()
        op.prepare_fold(*bad)
        index=np.flatnonzero(args[3]=="room1")[0]; bad[1]=args[1].copy(); bad[1][index,args[2][index]]=0
        bad[1][index]/=bad[1][index].sum()
        with self.assertRaisesRegex(ValueError,"p0=0"): op.prepare_fold(*bad)

    def test03_token_sort_member_means_and_class_relabel(self):
        d=self.data; pairs=list(zip(d["token_room"].tolist(),d["token_min_row"].tolist()))
        self.assertEqual(pairs,sorted(pairs))
        lookup={int(r):i for i,r in enumerate(d["row"])}
        for t in range(len(d["token_label"])):
            members=d["token_member_rows"][d["token_member_offsets"][t]:d["token_member_offsets"][t+1]]
            indices=[lookup[int(r)] for r in members]
            np.testing.assert_array_equal(d["token_mean"][t],d["feat"][indices].mean(0))
        perm=np.random.default_rng(3).permutation(57); inverse=np.argsort(perm); a=self.args
        dp=op.prepare_fold(a[0],a[1][:,perm],inverse[a[2]],a[3],a[4])
        np.testing.assert_array_equal(d["token_mean"],dp["token_mean"])
        np.testing.assert_array_equal(d["token_member_rows"],dp["token_member_rows"])
        np.testing.assert_array_equal(inverse[d["token_label"]],dp["token_label"])

    def test04_relation_resource_and_sattolo_identity(self):
        labels=np.repeat(np.arange(57),2)
        real,_=op.relation_matrix(labels,"relation_main",42,4)
        shuffled,perm=op.relation_matrix(labels,"relation_shuffle",42,4)
        self.assertTrue(np.all(perm!=np.arange(len(labels))))
        self.assertEqual(float(real.sum()),float(shuffled.sum()))
        np.testing.assert_array_equal(np.sort(labels[perm]),np.sort(labels))
        np.testing.assert_array_equal(perm,op.sattolo(len(labels),20261107+42+4))
        deploy,pd=op.relation_matrix(labels,"relation_shuffle",42)
        np.testing.assert_array_equal(pd,op.sattolo(len(labels),20261107+42))
        self.assertFalse(np.array_equal(perm,pd)); self.assertGreater(float((real-shuffled).abs().sum()),0.)
        blind,_=op.relation_matrix(labels,"label_blind",42); self.assertEqual(float(blind.sum()),0.)
        self.assertEqual(real.dtype,torch.float64)

    def test05_permutation_no_query_query_and_logmeanexp(self):
        state=initial(self.data); perm=np.random.default_rng(14).permutation(57)
        moved=op.permute_state_classes(state,perm)
        result=op.predict(self.query,self.p0,state); actual=op.predict(self.query,self.p0[:,perm],moved)
        np.testing.assert_allclose(actual["score"],result["score"][:,perm],atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(actual["prob"],result["prob"][:,perm],atol=1e-10,rtol=1e-10)
        reverse=op.predict(self.query[::-1].copy(),self.p0[::-1].copy(),state)
        np.testing.assert_allclose(reverse["prob"][::-1],result["prob"],atol=1e-10,rtol=1e-10)
        batches=np.concatenate([op.predict(self.query[i:i+1],self.p0[i:i+1],state)["prob"] for i in range(len(self.query))])
        np.testing.assert_allclose(batches,result["prob"],atol=1e-10,rtol=1e-10)
        # Duplicate identical class-room tokens: mean aggregation must not add log-count.
        d=self.data; x=op.tensor((self.query-d["mu"])/d["s"]); support=op.tensor((d["token_mean"]-d["mu"])/d["s"])
        params=op.init_parameters(42); labels=d["token_label"]; rel,_=op.relation_matrix(labels,"pair_only",42)
        s=op.set_scores(x,support,labels,params,rel,"pair_only")
        twice=torch.cat((support,support)); lab=np.r_[labels,labels]; r,_=op.relation_matrix(lab,"pair_only",42)
        doubled=op.set_scores(x,twice,lab,params,r,"pair_only")
        self.assertTrue(torch.allclose(s,doubled,atol=1e-12,rtol=1e-12))

    def test06_alpha_zero_copy_and_nonzero_p0_support(self):
        state=initial(self.data,alpha=0.); p=self.p0.astype(np.float32); p[:,2]=0; p/=p.sum(1,keepdims=True); p*=1+2e-7
        result=op.predict(self.query,p,state)
        self.assertEqual(result["prob"].dtype,p.dtype); self.assertEqual(result["prob"].tobytes(),p.tobytes()); self.assertTrue(result["alpha_zero_copy_exact"])
        state["alpha"]=np.asarray(.3); result=op.predict(self.query,p,state)
        self.assertEqual(np.count_nonzero(result["prob"][:,2]),0)
        raw=p.astype(float)*np.exp(.3*result["score"]-.3*result["score"].max(1,keepdims=True)); raw/=raw.sum(1,keepdims=True)
        np.testing.assert_allclose(raw,result["prob"],atol=2e-15,rtol=1e-12)

    def test07_grad_and_same_4866_parameter_initialization(self):
        params=op.init_parameters(42); self.assertEqual(sum(v.numel() for v in params.values()),4866)
        for branch in op.BRANCHES:
            other=op.init_parameters(42)
            for k in params: self.assertTrue(torch.equal(params[k],other[k]))
        d=self.data; q=op.tensor((self.query-d["mu"])/d["s"]); support=op.tensor((d["token_mean"]-d["mu"])/d["s"])
        labels=d["token_label"]; relation,_=op.relation_matrix(labels,"relation_main",42)
        score=op.set_scores(q,support,labels,params,relation,"relation_main")
        loss=-op.anchor_log_probs(op.tensor(self.p0),score,params["alpha"])[torch.arange(len(q)),torch.as_tensor(self.args[2][:len(q)])].mean()
        loss.backward(); self.assertTrue(torch.isfinite(params["alpha"].grad)); self.assertGreater(float(params["alpha"].grad.abs()),0.)
        for key in ("E","WQ","WK","WV"):
            self.assertEqual(float(params[key].grad.abs().max()),0.)
        eps=1e-6
        def value(a): return -op.anchor_log_probs(op.tensor(self.p0),score.detach(),op.tensor(a))[torch.arange(len(q)),torch.as_tensor(self.args[2][:len(q)])].mean()
        numerical=(value(eps)-value(-eps))/(2*eps)
        self.assertAlmostEqual(float(numerical),float(params["alpha"].grad),places=8)

    def test08_fixed_256_updates_two_seeds_four_arms_npz(self):
        d=self.data; source={k:v.copy() for k,v in d.items()}; schedules={}; final=None
        for seed in (42,43):
            for branch in op.BRANCHES:
                result=op.fit_one(d,branch,seed,device="cpu"); trace=result["trace"]; state=result["state"]; diag=result["diagnostics"]
                self.assertEqual([r["step"] for r in trace],list(range(257))); self.assertEqual(diag["updates"],256)
                self.assertEqual(diag["nominal_parameters"],4866); self.assertEqual(trace[0]["alpha"],0.)
                self.assertEqual(state["E"].dtype,np.float64)
                self.assertTrue(all(np.isfinite(v) for r in trace for k,v in r.items() if k!="room"))
                if seed in schedules: np.testing.assert_array_equal(schedules[seed],result["episode_schedule"])
                else: schedules[seed]=result["episode_schedule"]
                if branch in ("label_blind","pair_only"): self.assertEqual(float(state["beta"]),np.log(2.))
                pred=op.predict(self.query,self.p0,state); self.assertTrue(np.isfinite(pred["prob"]).all())
                np.testing.assert_allclose(pred["prob"].sum(1),1.,atol=2e-15)
                final=state
        for k in d: np.testing.assert_array_equal(d[k],source[k])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"state.npz"; np.savez(path,**final)
            with np.load(path,allow_pickle=False) as z: restored={k:z[k] for k in z.files}
            self.assertTrue(all(v.dtype.kind!="O" for v in restored.values()))
            np.testing.assert_allclose(op.predict(self.query,self.p0,restored)["prob"],op.predict(self.query,self.p0,final)["prob"],atol=1e-12,rtol=1e-12)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test09_missing_context_no_eligible_and_finite_contract(self):
        x,p,y,r,rows=self.args
        only=r=="room0"
        with self.assertRaisesRegex(ValueError,"eligible"): op.prepare_fold(x[only],p[only],y[only],r[only],rows[only])
        missing=y!=56
        with self.assertRaisesRegex(ValueError,"57"): op.prepare_fold(x[missing],p[missing],y[missing],r[missing],rows[missing])
        with self.assertRaisesRegex(ValueError,"nonfinite"): op.predict(self.query*np.nan,self.p0,initial(self.data))
        with self.assertRaisesRegex(ValueError,"scale"): op.prepare_fold(np.ones_like(x),p,y,r,rows)


if __name__=="__main__":
    unittest.main(argv=[__file__]+remaining,verbosity=2)
