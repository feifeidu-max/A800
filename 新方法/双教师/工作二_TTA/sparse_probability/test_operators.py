"""Sparse probability tests on synthetic points only; --operators is self-written."""
import argparse
import importlib.util
import json
import unittest
import numpy as np

parser=argparse.ArgumentParser(); parser.add_argument('--operators',required=True); args,rest=parser.parse_known_args()
spec=importlib.util.spec_from_file_location('sparse_probability_test',args.operators); op=importlib.util.module_from_spec(spec); spec.loader.exec_module(op)


def features(n):
    x=np.zeros((n,256),np.float64); x[:,0]=1.; x[:,1]=np.arange(n)*.1
    return x


def random_prob(n,seed=42):
    q=np.random.default_rng(seed).random((n,57)); q[:,7]=0.; q/=q.sum(1,keepdims=True); return q


class SparseTests(unittest.TestCase):
    def test01_voxel_pool_inverse_unit_and_zero_fail(self):
        xyz=np.array([[.01,.02,0],[.04,.03,0],[.06,0,0],[-.01,0,0]])
        feat=features(4); coord0=xyz.copy(); feat0=feat.copy(); p=op.pool_geometry(xyz,feat)
        np.testing.assert_array_equal(p['voxel_key'],[[-1,0,0],[0,0,0],[1,0,0]])
        np.testing.assert_array_equal(p['inverse'],[1,1,2,0]); np.testing.assert_array_equal(p['node_count'],[1,2,1])
        np.testing.assert_allclose(p['node_coord'][1],[.025,.025,0],atol=1e-16)
        expected=feat[:2].mean(0); expected/=np.linalg.norm(expected)
        np.testing.assert_allclose(p['node_feat'][1],expected,atol=1e-16)
        np.testing.assert_array_equal(xyz,coord0); np.testing.assert_array_equal(feat,feat0)
        with self.assertRaisesRegex(ValueError,'norm'): op.pool_geometry(xyz,np.zeros_like(feat))
        with self.assertRaisesRegex(ValueError,'nonfinite'): op.pool_geometry(xyz*np.nan,feat)

    def test02_radius_k_tie_union_cross_block_and_isolate(self):
        xyz=np.array([[0,0,0],[.1,0,0],[-.1,0,0],[0,.1,0],[0,-.1,0],[0,0,.1],[0,0,-.1],[.1,.1,0],[3,3,3]])
        p=op.pool_geometry(xyz,features(len(xyz))); graph=op.build_graph(p); edges=graph['unique_edge']
        self.assertEqual(edges.dtype,np.int64); self.assertTrue(np.all(edges[:,0]<edges[:,1]))
        self.assertEqual(len(edges),len(np.unique(edges,axis=0)))
        matrix,_=op._matrix(graph); self.assertTrue(np.array_equal((matrix!=0).toarray(),(matrix.T!=0).toarray()))
        isolated=int(p['inverse'][-1]); self.assertTrue(graph['isolated_mask'][isolated]); self.assertEqual(int(graph['isolated_count']),1)
        row=matrix.toarray().sum(1); np.testing.assert_allclose(row[~graph['isolated_mask']],1.,atol=1e-15)
        ids=np.flatnonzero(np.arange(len(p['node_coord']))!=p['inverse'][0]); d=((p['node_coord'][ids]-p['node_coord'][p['inverse'][0]])**2).sum(1)
        expected=ids[(d<=.3**2)][np.lexsort((ids[d<=.3**2],d[d<=.3**2]))[:6]]
        for j in expected: self.assertIn(tuple(sorted((int(p['inverse'][0]),int(j)))),set(map(tuple,edges)))
        line=np.column_stack((np.arange(130)*.051,np.zeros(130),np.zeros(130))); linear=op.pool_geometry(line,features(130)); g=op.build_graph(linear)
        i=np.flatnonzero(linear['node_count']>0)[127]; self.assertTrue(any(a<=i<b and b>=128 for a,b in g['unique_edge']))
        self.assertGreater(int(g['underflow_edge_count']),0)
        self.assertEqual(int(g['undirected_edge_count']-g['underflow_edge_count']),len(g['csr_indices'])//2)
        op._matrix(g)

    def test03_node_prob_pool_and_count_validation(self):
        xyz=np.array([[0.,0,0],[.01,0,0],[.1,0,0]]); p=op.pool_geometry(xyz,features(3)); q=random_prob(3); q0=q.copy()
        got=op.pool_probability(q,p['inverse'],p['node_count'])
        np.testing.assert_allclose(got[0],q[:2].mean(0),atol=0,rtol=0); np.testing.assert_array_equal(q,q0)
        with self.assertRaisesRegex(ValueError,'counts'): op.pool_probability(q,p['inverse'],p['node_count']+1)
        bad=q.copy(); bad[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'invalid'): op.pool_probability(bad,p['inverse'],p['node_count'])

    def test04_dense_reference_t1_t10_and_last_message(self):
        xyz=np.array([[0.,0,0],[.1,0,0],[.19,0,0],[2.,0,0]])
        graph=op.build_graph(op.pool_geometry(xyz,features(4))); q=random_prob(4); mat,_=op._matrix(graph); dense=mat.toarray()
        for lam in (1.,2.):
            for steps in (1,10):
                y=q.copy()
                for i in range(steps):
                    msg=dense@y; logits=np.where(q>0,np.log(np.where(q>0,q,1)),-np.inf)+lam*msg
                    v=np.exp(logits-logits.max(1,keepdims=True)); v/=v.sum(1,keepdims=True)
                    v[graph['isolated_mask']]=q[graph['isolated_mask']]; y=v
                actual=op.propagate(q,graph,lam,steps)
                np.testing.assert_allclose(actual['node_prob'],y,atol=2e-16,rtol=1e-14)
                np.testing.assert_allclose(actual['message'],msg,atol=2e-16,rtol=1e-14)
                self.assertEqual(len(actual['trace']),steps); json.dumps(actual['trace'],allow_nan=False)
        self.assertEqual(op.propagate(q,graph,1.,1)['node_prob'][:,7].sum(),0.)

    def test05_lambda_zero_noedge_and_isolated_copy(self):
        xyz=np.array([[0.,0,0],[.1,0,0],[2.,0,0]]); graph=op.build_graph(op.pool_geometry(xyz,features(3))); q=random_prob(3)
        node=op.propagate(q,graph,0.,10); self.assertEqual(node['node_prob'].tobytes(),q.tobytes())
        raw=q.astype(np.float32); inverse=np.arange(3,dtype=np.int64)
        zero=op.lift_probability(raw,inverse,node['message'],0.,graph['isolated_mask'])
        self.assertEqual(zero.dtype,np.float32); self.assertEqual(zero.tobytes(),raw.tobytes())
        node=op.propagate(q,graph,2.,10); lifted=op.lift_probability(raw,inverse,node['message'],2.,graph['isolated_mask'])
        self.assertEqual(lifted.dtype,np.float64); np.testing.assert_array_equal(lifted[graph['isolated_mask']],raw[graph['isolated_mask']].astype(np.float64))
        self.assertEqual(lifted[:,7].sum(),0.)
        graph2=op.build_graph(op.pool_geometry(np.array([[0.,0,0],[2.,0,0]]),features(2))); q2=random_prob(2)
        result=op.propagate(q2,graph2,1.,10); np.testing.assert_array_equal(result['node_prob'],q2)
        raw2=q2.astype(np.float32); lifted2=op.lift_probability(raw2,np.arange(2,dtype=np.int64),result['message'],1.,graph2['isolated_mask'])
        self.assertEqual(lifted2.tobytes(),raw2.tobytes()); self.assertEqual(lifted2.dtype,raw2.dtype)

    def test06_split_reverse_lift_and_no_mutation(self):
        xyz=np.array([[0.,0,0],[.01,0,0],[.1,0,0],[2.,0,0]]); p=op.pool_geometry(xyz,features(4)); g=op.build_graph(p); q=random_prob(4)
        node=op.pool_probability(q,p['inverse'],p['node_count']); message=op.propagate(node,g,1.,10)['message']; before=q.copy()
        full=op.lift_probability(q,p['inverse'],message,1.,g['isolated_mask'])
        chunks=np.concatenate([op.lift_probability(q[i:i+1],p['inverse'][i:i+1],message,1.,g['isolated_mask']) for i in range(len(q))])
        reverse=op.lift_probability(q[::-1].copy(),p['inverse'][::-1].copy(),message,1.,g['isolated_mask'])
        np.testing.assert_allclose(full,chunks,atol=1e-10,rtol=0); np.testing.assert_allclose(full,reverse[::-1],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(q,before)

    def test07_all_identical_feature_sigma_and_invalid_graph(self):
        xyz=np.array([[0.,0,0],[.1,0,0],[.2,0,0]]); f=np.zeros((3,256)); f[:,0]=1
        graph=op.build_graph(op.pool_geometry(xyz,f)); self.assertEqual(float(graph['sigma2']),1.)
        np.testing.assert_allclose(graph['csr_weight'],1/2,atol=1e-15)
        bad=dict(graph); bad['csr_weight']=graph['csr_weight'].copy(); bad['csr_weight'][0]=-1
        with self.assertRaisesRegex(ValueError,'entries'): op.propagate(random_prob(3),bad,1.,1)
        bad=dict(graph); bad['csr_indices']=graph['csr_indices'].copy(); bad['csr_indices'][0]=0
        with self.assertRaises(ValueError): op.propagate(random_prob(3),bad,1.,1)
        with self.assertRaisesRegex(ValueError,'steps'): op.propagate(random_prob(3),graph,1.,0)

    def test08_zero_support_and_direct_lift_formula(self):
        xyz=np.array([[0.,0,0],[.1,0,0]]); graph=op.build_graph(op.pool_geometry(xyz,features(2))); q=random_prob(2)
        result=op.propagate(q,graph,2.,1); actual=op.lift_probability(q,np.arange(2,dtype=np.int64),result['message'],2.,graph['isolated_mask'])
        direct=q*np.exp(2*result['message']); direct/=direct.sum(1,keepdims=True)
        np.testing.assert_allclose(actual,direct,atol=1e-16,rtol=1e-14)
        self.assertEqual(np.count_nonzero(actual[:,7]),0)
        bad=result['message'].copy(); bad[0,0]=np.inf
        with self.assertRaisesRegex(ValueError,'invalid'): op.lift_probability(q,np.arange(2,dtype=np.int64),bad,1.)


if __name__=='__main__': unittest.main(argv=[__file__]+rest,verbosity=2)
