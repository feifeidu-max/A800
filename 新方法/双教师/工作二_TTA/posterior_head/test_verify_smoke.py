#!/usr/bin/env python3
"""Synthetic CPU tests for N11-A independent evidence verification."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

SPEC=importlib.util.spec_from_file_location('n11_audit_tested',Path(__file__).with_name('verify_smoke.py'))
V=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(V)


class BasicTests(unittest.TestCase):
    def tensors(self,n=5):
        rng=np.random.default_rng(11)
        base=rng.normal(size=(n,12,256)).astype(np.float32)
        novel=rng.normal(size=(n,45,256)).astype(np.float32)
        wb=rng.normal(size=(1,256)).astype(np.float32)
        wn=rng.normal(size=(1,256)).astype(np.float32)
        logits=np.concatenate((base@wb[0],novel@wn[0]),axis=1).astype(np.float32)
        return base,novel,wb,wn,logits,logits.copy()

    def test_float64_linear_matches_saved_float32(self):
        values=self.tensors()
        result,receipt=V.linear(*values)
        self.assertEqual(result.dtype,np.float64)
        self.assertEqual(receipt['rows'],5)
        self.assertGreaterEqual(receipt['cpu_linear_maxabs'],0)
        for value in values:
            self.assertTrue(np.isfinite(value).all())

    def test_empty_selected_fragment(self):
        result,receipt=V.linear(*self.tensors(0))
        self.assertEqual(result.shape,(0,57))
        self.assertEqual(receipt['cpu_linear_maxabs'],0)

    def test_hidden_weights_logits_corruption_rejected(self):
        original=self.tensors()
        for index in (0,1,2,3,4,5):
            changed=[value.copy() for value in original]
            changed[index].flat[0]+=np.float32(1)
            with self.assertRaises(ValueError,msg=str(index)): V.linear(*changed)
        changed=[value.copy() for value in original]; changed[0].flat[0]=np.nan
        with self.assertRaises(ValueError): V.linear(*changed)

    def test_source_tolerance_and_argmax_are_separate_hard_gates(self):
        values=list(self.tensors())
        values[-1]=values[-1].copy(); values[-1][0,0]+=.01
        with self.assertRaises(ValueError): V.linear(*values)
        values=list(self.tensors()); values[0]=values[0].astype(np.float64)
        with self.assertRaises(ValueError): V.linear(*values)

    def test_multiple_fragment_visits_aggregate_and_coverage(self):
        rows=np.array([1,0,1,2,0],np.int64)
        logits=np.zeros((5,57)); logits[np.arange(5),[0,1,2,3,4]]=2
        probability=V.softmax(logits)
        result,count=V.aggregate(probability,rows,3)
        np.testing.assert_array_equal(count,[2,2,1])
        np.testing.assert_allclose(result[1],(probability[0]+probability[2])/2,rtol=0,atol=1e-15)
        with self.assertRaises(ValueError): V.aggregate(probability,rows,4)
        with self.assertRaises(ValueError): V.aggregate(probability,rows.astype(np.int32),3)

    def test_exact_binding_paths_and_fresh_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'runtime.json').write_bytes(b'{}')
            audit=V.Audit(directory,'a'*64,'b'*64)
            audit.bind('runtime.json',V.sha(root/'runtime.json'))
            self.assertEqual(audit.hashes['runtime.json']['bytes'],2)
            for bad in ('../runtime.json','/runtime.json','x//y','C:/runtime.json','x\\y'):
                with self.assertRaises(ValueError): audit.bind(bad)
            with self.assertRaises(ValueError): audit.bind('runtime.json','0'*64)

    def test_strict_JSON_and_bool(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'data.json'
            for content in ('{"x":1,"x":2}','{"x":NaN}'):
                path.write_text(content)
                with self.assertRaises(ValueError): V.read(path)
        with self.assertRaises(ValueError): V.equal(1,True,'gate')

    def test_safe_npz_rejects_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'evidence.npz'
            np.savez(path,hidden=np.array([{}],dtype=object))
            with self.assertRaises(ValueError): V.load(path)

    def test_CLI_preserves_failed_receipt_binding_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'attempt'; root.mkdir()
            output=Path(directory)/'audit.json'
            argv=['--out-dir',str(root),'--summary-sha256','a'*64,'--seal-sha256','b'*64,'--output-json',str(output)]
            result=dict(passed=False,out_dir=str(root),summary_sha256='a'*64,seal_sha256='b'*64,
                        checks=[],error='synthetic missing evidence')
            with mock.patch.object(V,'verify',return_value=result): self.assertEqual(V.main(argv),1)
            self.assertEqual(V.read(output),result)
            with self.assertRaises(ValueError): V.main(argv)
            argv[-1]=str(root/'audit.json')
            with self.assertRaises(ValueError): V.main(argv)

    def test_python38_and_worker_line_budget(self):
        for path in (Path(V.__file__),Path(__file__)):
            source=path.read_text(encoding='utf-8')
            ast.parse(source,feature_version=(3,8))
            if path==Path(V.__file__): self.assertLessEqual(len(source.splitlines()),220)
        self.assertNotIn('torch',V.__dict__)


def save_json(path,value):
    Path(path).write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


class Fixture:
    def __init__(self,root):
        self.root=Path(root); self.root.mkdir()
        rng=np.random.default_rng(511)
        self.wb=rng.normal(size=(1,256)).astype(np.float32)
        self.wn=rng.normal(size=(1,256)).astype(np.float32)
        pieces=[]; fragments=[]; running=np.zeros(3,np.int32)
        ids=np.array([2,5,8],np.int64); bank=np.array([0,2,4],np.int64)
        for fi,(raw_index,chosen) in enumerate(((np.array([0,2,5,8,9]),[0,1,2]),
                                               (np.array([1,2,5,8,7]),[0,1,2]),
                                               (np.array([0,1,3,4,6,7,9]),[]))):
            selected=np.array(chosen,np.int64); local=np.array([int(np.flatnonzero(raw_index==ids[i])[0]) for i in selected],np.int64)
            n=len(selected); running[selected]+=1
            base=rng.normal(size=(n,12,256)).astype(np.float32)
            novel=rng.normal(size=(n,45,256)).astype(np.float32)
            logits=np.concatenate((base@self.wb[0],novel@self.wn[0]),axis=1).astype(np.float32)
            part=dict(base_hidden=base,novel_hidden=novel,source_logits=logits,local_index=local,
                      point_id=ids[selected],bank_row_index=bank[selected],fragment_index=np.full(n,fi,np.int32),
                      visit_count=running[selected].copy())
            pieces.append(part)
            fragments.append(dict(fragment_index=fi,N=len(raw_index),M=n,status='verified',local_rows=local.tolist(),
                point_id=ids[selected].tolist(),bank_row_index=bank[selected].tolist(),calls=dict(base=1,novel=1,model=1),
                parity=dict(maxabs=0.,argmaxdiff=0,softmaxmaxabs=0.,elementwise_close=True,rtol=1e-5,atol=1e-5,passed=True),
                selected_sha256={key:V.hashlib.sha256(value.tobytes()).hexdigest() for key,value in part.items()}))
        self.data={key:np.concatenate([part[key] for part in pieces],axis=0) for key in pieces[0]}
        rows=np.array([0,1,2,0,1,2],np.int64)
        probs,_=V.aggregate(V.softmax(self.data['source_logits']),rows,3)
        self.data.update(selected_point_id=ids,selected_bank_row_index=bank,selected_coord=np.zeros((3,3),np.float32),
                         selected_visit_count=running,selected_prob=probs.astype(np.float32),source_prob=probs.astype(np.float32))
        self.head={'classifier.4.weight':self.wb,'classifier_n.4.weight':self.wn,
                   'base_proto':np.zeros((12,256),np.float32),'novel_proto':np.zeros((45,256),np.float32)}
        self.proof=dict(schema_version=1,fragments=fragments,aggregate=dict(maxabs=0.,atol=1e-6,rtol=0.,argmaxdiff=0,passed=True),
                        passed=True,raw_points=10,selected_centers=3,selected_visits=6,raw_count_min=1,raw_count_max=2,
                        forward_count=3,full_p0_saved=False,full_hidden_cloned=False)
        state=dict(rng={key:'a'*(128 if key=='numpy' else 64) for key in ('python','numpy','torch_cpu','torch_cuda')},backend=dict(cpu_threads=4))
        self.state=dict(model_before=V.MODEL_SHA,model_after=V.MODEL_SHA,parameters_and_buffers_unchanged=True,
                        rng_backend_before=state,rng_backend_after=state,scene_rng_restored=True,replay_rng_unchanged=True)
        adapter='e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31'
        helper='59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21'
        self.runtime=dict(initial=state,source_model_state=V.MODEL_SHA,seed=20261106,adapter_sha256=adapter,
                          helper_sha256=helper,engineering_only=True,geometry_only=True,native_model_loaded=False)
        inputs={'/frozen/control_memory.npz':V.BANK_SHA,'/frozen/manifest.json':V.MANIFEST_SHA,
                '/frozen/cache_source.py':helper,'/frozen/adapter.py':adapter,
                '/frozen/cfg_regis1.py':'4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
                '/frozen/regis1_model_last.pth':'9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
                '/frozen/feature_io.py':'1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'}
        geo={key:'b'*64 for key in ('coord','color','normal')}
        inputs.update({'/frozen/train/scene0000_00/'+key+'.npy':value for key,value in geo.items()})
        self.identity=dict(input_sha256=inputs,geometry_before=geo,geometry_after=geo,scene='scene0000_00',split='train',
                           bank_rows=bank.tolist(),coord_bitwise_equal=True,all_inputs_unchanged=True,labels_decompressed=False,
                           raw_GT_read=False,placeholder_minus_one=True,model_fields_allowlisted=True)
        self.summary=dict(status='completed',completed=True,smoke_passed=True,engineering_only=True,accuracy_evaluated=False,
                           method_success=False,calibration_allowed=False,labels_read=False,next_task=False,scene='scene0000_00',
                           phase='finished',physical_gpu=7,cpu_threads=4,model_sha256=V.MODEL_SHA,fragments=3,selected_centers=3,
                           selected_visits=6,raw_count_min=1,elapsed_seconds=5.,costs=dict(initialization_seconds=1.,
                           source_capture_seconds=2.,replay_seconds=.1,aggregation_seconds=.1,proof_io_seconds=.1,
                           total_seconds=4.,peak_allocated_bytes=100,peak_reserved_bytes=200))
        self.save()

    def save(self,refresh_proofs=False):
        if refresh_proofs:
            offset=0
            for item in self.proof['fragments']:
                end=offset+item['M']
                item['selected_sha256']={key:V.hashlib.sha256(self.data[key][offset:end].tobytes()).hexdigest()
                     for key in item['selected_sha256']}
                offset=end
        np.savez(self.root/'selected_activations.npz',**self.data); np.savez(self.root/'head_state.npz',**self.head)
        for name,value in (('runtime.json',self.runtime),('state.json',self.state),('parity.json',self.proof),('input_identity.json',self.identity)):
            save_json(self.root/name,value)
        files={name:V.sha(self.root/name) for name in V.FILES}
        save_json(self.root/'seal.json',dict(status='sealed',files=files,engineering_only=True,method_success=False,labels_read=False))
        self.summary.update(artifact_sha256=files,seal_sha256=V.sha(self.root/'seal.json'))
        for name in ('summary.json','run.json','progress.json'): save_json(self.root/name,self.summary)

    def verify(self): return V.verify(str(self.root),V.sha(self.root/'summary.json'),V.sha(self.root/'seal.json'))


class SavedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.fixture=Fixture(Path(self.tmp.name)/'attempt')
    def tearDown(self): self.tmp.cleanup()

    def test_complete_evidence_empty_fragment_and_multiple_visits(self):
        result=self.fixture.verify()
        self.assertTrue(result['passed'],result.get('error'))
        self.assertIs(type(result['passed']),bool)
        self.assertEqual(result['seal_name'],'seal.json')
        self.assertEqual(result['out_dir'],str(self.fixture.root))
        self.assertEqual(result['cpu_linear_details']['rows'],6)

    def test_claimed_parity_cannot_hide_actual_hidden_corruption(self):
        self.fixture.data['base_hidden'][0,0,0]+=1
        self.fixture.save(refresh_proofs=True)
        result=self.fixture.verify()
        self.assertFalse(result['passed']); self.assertIn('rounding bound',result['error'])

    def test_saved_weight_corruption_independently_rejected(self):
        self.fixture.head['classifier_n.4.weight'][0,0]+=1; self.fixture.save()
        self.assertIn('rounding bound',self.fixture.verify()['error'])

    def test_visit_ordinal_and_fragment_hash_rejected(self):
        self.fixture.data['visit_count'][3]=1; self.fixture.save(refresh_proofs=True)
        self.assertIn('ordinal',self.fixture.verify()['error'])
        self.fixture.data['visit_count'][3]=2; self.fixture.save(refresh_proofs=True)
        self.fixture.proof['fragments'][0]['selected_sha256']['base_hidden']='0'*64; self.fixture.save()
        self.assertIn('fragment tensor',self.fixture.verify()['error'])

    def test_support_aggregation_cannot_be_replaced_by_producer_assertion(self):
        self.fixture.data['selected_prob'][0]=np.roll(self.fixture.data['selected_prob'][0],1)
        self.fixture.save()
        self.assertIn('aggregation',self.fixture.verify()['error'])

    def test_GT_state_calls_and_tolerance_flags_rejected(self):
        self.fixture.identity['labels_decompressed']=True; self.fixture.save()
        self.assertFalse(self.fixture.verify()['passed'])
        self.fixture.identity['labels_decompressed']=False
        self.fixture.state['model_after']='0'*64; self.fixture.save()
        self.assertFalse(self.fixture.verify()['passed'])
        self.fixture.state['model_after']=V.MODEL_SHA
        self.fixture.proof['fragments'][2]['calls']['base']=0; self.fixture.save()
        self.assertFalse(self.fixture.verify()['passed'])
        self.fixture.proof['fragments'][2]['calls']['base']=1
        self.fixture.proof['fragments'][0]['parity']['atol']=1e-4; self.fixture.save()
        self.assertFalse(self.fixture.verify()['passed'])

    def test_strict_seal_and_final_receipts(self):
        result=V.verify(str(self.fixture.root),'0'*64,V.sha(self.fixture.root/'seal.json'))
        self.assertFalse(result['passed'])
        (self.fixture.root/'unsealed.npz').write_bytes(b'x')
        self.assertFalse(self.fixture.verify()['passed'])
        (self.fixture.root/'unsealed.npz').unlink()
        value=V.read(self.fixture.root/'run.json'); value['completed']=False; save_json(self.fixture.root/'run.json',value)
        self.assertFalse(self.fixture.verify()['passed'])


if __name__=='__main__': unittest.main()
