#!/usr/bin/env python3
"""Eight bounded synthetic CPU tests; no datasets, labels, models, or CUDA calls."""
import ast
import importlib.util
from pathlib import Path
import unittest
import torch

torch.set_num_threads(4)
SPEC=importlib.util.spec_from_file_location('typed_soft_transport',Path(__file__).with_name('operators.py'))
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def patch(counts=(6,11)):
    gen=torch.Generator(device='cpu').manual_seed(61107)
    x=torch.randn((len(counts),33,3),generator=gen,dtype=torch.float64)*.04
    n=torch.randn((len(counts),33,3),generator=gen,dtype=torch.float64)
    mask=torch.arange(33)[None,:] < torch.tensor(counts)[:,None]
    x[~mask]=float('nan'); n[~mask]=float('nan')
    return x,n,mask


def cycle(mask):
    p=torch.arange(33).expand(len(mask),-1).clone()
    for b in range(len(mask)):
        indices=torch.where(mask[b])[0][1:]; p[b,indices]=indices.roll(1)
    return p


class OperatorTests(unittest.TestCase):
    def test_01_marginals_pin_padding_variable_counts(self):
        x,n,mask=patch((6,12,33)); y,v,support=patch((8,17,33)); y=y*.8
        result=M.solve_pair_batch(x,n,y,v,mask,support,cycle(support)); p,q=M.masses(mask),M.masses(support)
        self.assertEqual(set(result),{'uniform','OT','radial_OT','FGW','relation_shuffle'})
        self.assertTrue(torch.equal(p[:,0],torch.full((3,),1/33,dtype=torch.float64)))
        for branch in result.values():
            T=branch['coupling']; self.assertEqual(T.dtype,torch.float64); self.assertEqual(T.shape,(3,33,33)); self.assertTrue(branch['gate']['passed'].all())
            torch.testing.assert_close(T.sum(2),p,rtol=0,atol=1e-6); torch.testing.assert_close(T.sum(1),q,rtol=0,atol=1e-6)
            self.assertTrue((T[:,0,1:]==0).all() and (T[:,1:,0]==0).all()); self.assertTrue((T[:,0,0]==1/33).all())
            self.assertTrue((T[~(mask[:,:,None]&support[:,None,:])]==0).all())
        with self.assertRaises(ValueError): M.masses(torch.zeros((1,33),dtype=torch.bool))
    def test_02_histogram_reference_cost_range_and_radial_scaling(self):
        x,n,mask=patch((6,)); data=M.prepare_patch(x,n,mask); h=data['hist'][0,:6]
        xyz=x[0,:6]; unit=n[0,:6]/torch.linalg.vector_norm(n[0,:6],dim=1,keepdim=True)
        expected=[]
        for i in range(6):
            keep=torch.arange(6)!=i; distances=torch.linalg.vector_norm(xyz[keep]-xyz[i],dim=1); dot=(unit[keep]@unit[i]).abs().clamp(0,1)
            expected.append(torch.cat([torch.histc(distances,bins=8,min=0,max=.6)/5,torch.histc(dot,bins=8,min=0,max=1)/5]))
        torch.testing.assert_close(h,torch.stack(expected),rtol=0,atol=0)
        torch.testing.assert_close(h.reshape(6,2,8).sum(-1),torch.ones((6,2),dtype=torch.float64),rtol=0,atol=1e-15)
        hs=data['hist'].clone(); hs[:,:,:8]=hs[:,:,:8].roll(3,dims=2); hs[:,:,8:]=hs[:,:,8:].roll(2,dims=2)
        cost=M.pair_cost(data['hist'],hs,mask,mask); self.assertTrue(((cost>=0)&(cost<=1+1e-12)).all())
        result=M.solve_costs(cost,data['D'],data['D'],data['mass'],data['mass'],mask,mask)
        torch.testing.assert_close(result['OT']['coupling'],M.sinkhorn(.5*cost,data['mass'],data['mass']),rtol=0,atol=0)
        radial=(data['D'][:,:,0,None]-data['D'][:,None,:,0]).square()
        torch.testing.assert_close(result['radial_OT']['coupling'],M.sinkhorn(.5*cost+M.BETA*radial,data['mass'],data['mass']),rtol=0,atol=0)
    def test_03_relation_energy_explicit_four_indices_and_center_factor(self):
        x,n,mask=patch((6,)); y=x.clone(); y[:,:6]*=1.3; a=M.prepare_patch(x,n,mask); b=M.prepare_patch(y,n,mask)
        cost=M.pair_cost(a['hist'],b['hist'],mask,mask); p=a['mass']; T=M.uniform(p,p)
        A,B,T6=a['D'][0,:6,:6],b['D'][0,:6,:6],T[0,:6,:6]
        delta=(A[:,None,:,None]-B[None,:,None,:]).square(); exact=(delta*T6[:,:,None,None]*T6[None,None,:,:]).sum()
        score=M.components(cost,a['D'],b['D'],T); torch.testing.assert_close(score['C_G'][0],exact,rtol=1e-13,atol=1e-15)
        context=(delta[1:,1:,1:,1:]*T6[1:,1:,None,None]*T6[None,None,1:,1:]).sum()
        radial=2*M.BETA*(((A[1:,0,None]-B[None,1:,0]).square())*T6[1:,1:]).sum()
        torch.testing.assert_close(exact,context+radial,rtol=1e-13,atol=1e-15)
        torch.testing.assert_close(score['E'],.5*score['C_M']+.5*score['C_G'],rtol=0,atol=0)
    def test_04_known_isometry_and_symmetry(self):
        x,n,mask=patch((6,)); R=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=torch.float64)
        y=x@R+torch.tensor([.01,.02,-.01]); v=n@R; a=M.prepare_patch(x,n,mask); b=M.prepare_patch(y,v,mask)
        torch.testing.assert_close(a['D'],b['D'],rtol=0,atol=1e-14); torch.testing.assert_close(a['hist'],b['hist'],rtol=0,atol=0)
        diag=torch.diag_embed(a['mass']); cost=M.pair_cost(a['hist'],b['hist'],mask,mask); energy=M.components(cost,a['D'],b['D'],diag)
        self.assertLess(float(energy['E'][0]),1e-14)
        T=M.uniform(a['mass'],b['mass']); forward=M.components(cost,a['D'],b['D'],T); reverse=M.components(cost.transpose(1,2),b['D'],a['D'],T.transpose(1,2))
        for key in forward: torch.testing.assert_close(forward[key],reverse[key],rtol=0,atol=1e-14)
    def test_05_determinism_no_mutation_and_fixed_iterations(self):
        x,n,mask=patch((6,)); y=x*.7; permutation=cycle(mask); inputs=[v.clone() for v in (x,n,y,mask,permutation)]
        first=M.solve_pair_batch(x,n,y,n,mask,mask,permutation); second=M.solve_pair_batch(x,n,y,n,mask,mask,permutation)
        for name in first:
            torch.testing.assert_close(first[name]['coupling'],second[name]['coupling'],rtol=0,atol=0); self.assertFalse(first[name]['coupling'].requires_grad)
        for old,new in zip(inputs,(x,n,y,mask,permutation)): torch.testing.assert_close(old,new,rtol=0,atol=0,equal_nan=True)
        self.assertEqual(first['FGW']['diagnostics']['outer_iterations'],10); self.assertEqual(first['FGW']['diagnostics']['sinkhorn_iterations_per_outer'],100)
        self.assertEqual(first['OT']['diagnostics']['sinkhorn_iterations'],100)
    def test_06_OT_FGW_difference_and_relation_shuffle_only(self):
        x,n,mask=patch((6,)); data=M.prepare_patch(x,n,mask); zero=torch.zeros_like(data['D']); p=data['mass']
        permutation=cycle(mask); Ds=M.shuffle_relation(data['D'],permutation,mask)
        result=M.solve_costs(zero,data['D'],Ds,p,p,mask,mask,permutation)
        self.assertGreater(float((result['OT']['coupling']-result['FGW']['coupling']).abs().max()),1e-5)
        torch.testing.assert_close(result['OT']['coupling'],result['uniform']['coupling'],rtol=0,atol=1e-14)
        expected=Ds[:,permutation[0],:][:,:,permutation[0]]; torch.testing.assert_close(M.shuffle_relation(Ds,permutation,mask),expected,rtol=0,atol=0)
        with self.assertRaises(ValueError): M.shuffle_relation(Ds,torch.arange(33)[None],mask)
        self.assertEqual(result['relation_shuffle']['diagnostics']['outer_iterations'],10)
    def test_07_hard_gate_rejects_invalid_not_stationarity(self):
        x,n,mask=patch((6,)); data=M.prepare_patch(x,n,mask); p=data['mass']; good=M.uniform(p,p); bad=good.clone(); bad[:,1,1]+=.001
        self.assertFalse(M.coupling_gate(bad,p,p,mask,mask)['passed'].all()); self.assertTrue(M.coupling_gate(good,p,p,mask,mask)['passed'].all())
        bad=good.clone(); bad[:,0,1]=.001; self.assertFalse(M.coupling_gate(bad,p,p,mask,mask)['passed'].all())
        broken=n.clone(); broken[0,1]=0
        with self.assertRaises(ValueError): M.prepare_patch(x,broken,mask)
        far=x.clone(); far[0,1,0]=2
        with self.assertRaises(ValueError): M.prepare_patch(far,n,mask)
    def test_08_cpu_only_portable_code_and_line_limit(self):
        source=Path(M.__file__).read_text(encoding='utf-8'); ast.parse(source); self.assertLessEqual(len(source.splitlines()),250)
        self.assertNotIn('rigid',M.__dict__); self.assertNotIn('.cuda(',source); self.assertEqual((M.ALPHA,M.EPS,M.OUTER,M.SINK),(.5,.05,10,100))
        x,n,mask=patch((6,)); self.assertEqual(M.prepare_patch(x.float(),n,mask)['D'].device.type,'cpu')


if __name__=='__main__': unittest.main(verbosity=2)
