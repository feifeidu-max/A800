"""Six CPU-only native adapter fixtures; no real checkpoint, PIC forward or CUDA."""
import ast
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import torch
from torch import nn

SPEC = importlib.util.spec_from_file_location('pic_native_adapter_tested', Path(__file__).with_name('adapter.py'))
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
SOURCE = Path(os.environ['PIC_SOURCE_FIXTURE']) if 'PIC_SOURCE_FIXTURE' in os.environ else Path(__file__).parents[1] / '实验记录/20261107_pic_n14/source_snapshot_v1/models/PIC_Sep.py'


class AdapterTests(unittest.TestCase):
    def test_01_fps_start_geometry_ties_unique_and_rng(self):
        points = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]]], dtype=torch.float64)
        state = torch.get_rng_state().clone()
        sampled, indices = A.native_fps(points, K=4)
        torch.testing.assert_close(indices, torch.tensor([[0,3,1,2]]))
        torch.testing.assert_close(sampled, points[:,[0,3,1,2]])
        repeated = torch.zeros(2,5,3)
        _, ties = A.native_fps(repeated, K=5)
        torch.testing.assert_close(ties, torch.arange(5).expand(2,-1))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(sampled.device.type, 'cpu')
        with self.assertRaises(ValueError): A.native_fps(points,K=5)
        with self.assertRaises(ValueError): A.native_fps(points,K=2,random_start_point=True)

    def test_02_knn_squared_sorted_ties_shape_and_tuple(self):
        query = torch.tensor([[[0.,0.,0.],[2.,0.,0.]]], dtype=torch.float64)
        support = torch.tensor([[[1.,0.,0.],[-1.,0.,0.],[0.,0.,0.],[2.,0.,0.]]], dtype=torch.float64)
        result = A.native_knn(query,support,K=4,return_nn=True)
        self.assertIsInstance(result,tuple)
        torch.testing.assert_close(result.idx,torch.tensor([[[2,0,1,3],[3,0,2,1]]]))
        torch.testing.assert_close(result.dists,torch.tensor([[[0.,1.,1.,4.],[0.,1.,4.,9.]]],dtype=torch.float64))
        torch.testing.assert_close(result.knn,support[torch.arange(1)[:,None,None],result.idx])
        many = torch.zeros(2,40,3)
        d,ids,neighbors = A.knn_points(many[:,:3],many,K=32,return_nn=False)
        self.assertEqual(d.shape,(2,3,32)); self.assertIsNone(neighbors)
        torch.testing.assert_close(ids,torch.arange(32).expand(2,3,-1))
        with self.assertRaises(ValueError): A.native_knn(query,support,K=5)

    def test_03_chamfer_official_sum_half_reference_grad_and_no_grad(self):
        x = torch.tensor([[[0.,0.,0.],[2.,0.,0.]]],dtype=torch.float64,requires_grad=True)
        y = torch.tensor([[[1.,0.,0.]]],dtype=torch.float64)
        # L2=mean([1,1])+mean([1])=2; official L1=(1+1)/2=1.
        torch.testing.assert_close(A.ChamferDistanceL2()(x,y),torch.tensor(2.,dtype=torch.float64))
        torch.testing.assert_close(A.ChamferDistanceL1()(x,y),torch.tensor(1.,dtype=torch.float64))
        ref = ((x[:,:,None]-y[:,None]).square().sum(-1))
        reference = ref.min(2).values.mean()+ref.min(1).values.mean()
        torch.testing.assert_close(A.ChamferDistanceL2()(x,y),reference)
        A.ChamferDistanceL2()(x,y).backward(); self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad(): self.assertFalse(A.ChamferDistanceL2()(x,y).requires_grad)
        self.assertEqual(list(A.ChamferDistanceL1().parameters()),[])
        with mock.patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('CUDA initialization forbidden')):
            self.assertIsInstance(A.ChamferDistanceL2().cuda(),nn.Module)
        z=torch.tensor([[[0.,0.,0.],[1.,0.,0.]]])
        torch.testing.assert_close(A.ChamferDistanceL2(ignore_zeros=True)(z,z),torch.tensor(0.))

    def test_04_source_sha_rejection_and_eval_only_standins(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'PIC_Sep.py'; p.write_text('raise RuntimeError("must not execute")',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'SHA256'): A.load_source(p)
        x=torch.ones(2,3)
        layer=A.DropPath(.1)
        with self.assertRaisesRegex(RuntimeError,'eval inference'): layer(x)
        layer.eval(); self.assertIs(layer(x),x)
        self.assertIs(A.trunc_normal_,nn.init.trunc_normal_)
        self.assertEqual(A.fixed_config().group_size,32); self.assertEqual(A.fixed_config().num_group,64)
        self.assertEqual(vars(A.fixed_config().transformer_config),dict(trans_dim=384,encoder_dims=384,depth=12,drop_path_rate=.1,num_heads=6,decoder_depth=4,decoder_num_heads=6,mask_ratio=.7,mask_type='rand'))

    def test_05_filtered_ast_classes_keys_and_small_constructor_no_gpu(self):
        self.assertTrue(SOURCE.is_file(),'fixed source snapshot required for AST/key fixture')
        text=SOURCE.read_text(encoding='utf-8'); original=ast.parse(text); filtered=A.filtered_ast(text)
        self.assertFalse(any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(filtered)))
        expected=[n for n in original.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        for node in expected:
            if isinstance(node,ast.ClassDef) and node.name=='PIC_Sep': node.decorator_list=[]
        self.assertEqual(ast.dump(filtered),ast.dump(ast.Module(body=expected,type_ignores=[])))
        modules_before=dict(sys.modules)
        state=torch.get_rng_state().clone()
        try:
            with mock.patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('no CUDA init')):
                module=A.load_source(SOURCE)
                config=A.fixed_config(); config.num_group=2; config.group_size=2
                config.transformer_config.trans_dim=12; config.transformer_config.encoder_dims=12
                config.transformer_config.depth=1; config.transformer_config.num_heads=3
                config.transformer_config.decoder_depth=1; config.transformer_config.decoder_num_heads=3
                model=module.PIC_Sep(config).eval()  # Constructor only, never forward.
            keys=set(model.state_dict())
            for key in ('MAE_encoder.encoder.first_conv.0.weight','MAE_encoder.encoder.second_conv.3.weight',
                        'MAE_encoder.blocks.blocks.0.attn.qkv.weight','MAE_encoder.mask_token',
                        'MAE_decoder.blocks.0.attn.qkv.weight','MAE_decoder.norm.weight','increase_dim.weight'):
                self.assertIn(key,keys)
            self.assertEqual(tuple(model.state_dict()['increase_dim.weight'].shape),(6,12,1))
            self.assertEqual(list(model.loss_func.parameters()),[])
            self.assertFalse(module.adapter_identity['bitwise_extension_parity_claim'])
            self.assertNotIn('MODELS',module.__dict__)
            self.assertEqual(set(sys.modules),set(modules_before))
            self.assertTrue(all(sys.modules[k] is v for k,v in modules_before.items()))
        finally: torch.set_rng_state(state)
        with self.assertRaisesRegex(ValueError,'nested imports'):
            A.filtered_ast(text+'\ndef injected():\n    import os\n')

    def test_06_strict_load_synthetic_only_explicit_keys_weights_only_and_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'synthetic.pth'; model=nn.Linear(2,1)
            original={k:torch.ones_like(v) for k,v in model.state_dict().items()}
            torch.save({'base_model':{'module.'+k:v for k,v in original.items()}},path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            real_load=torch.load
            with mock.patch.object(torch,'load',wraps=real_load) as loader:
                result=A.strict_load(model,path,expected_sha256=digest,state_key='base_model',strip_module_prefix=True)
            self.assertEqual(result.missing_keys,[]); self.assertEqual(result.unexpected_keys,[])
            self.assertTrue(loader.call_args.kwargs['weights_only'])
            for key,value in original.items(): torch.testing.assert_close(model.state_dict()[key],value)
            with self.assertRaisesRegex(ValueError,'container'): A.strict_load(model,path,expected_sha256=digest,state_key='model',strip_module_prefix=True)
            with self.assertRaisesRegex(RuntimeError,'Missing key'): A.strict_load(model,path,expected_sha256=digest,state_key='base_model',strip_module_prefix=False)
            torch.save({'base_model':{'module.weight':original['weight'],'weight':original['weight']}},path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'collision'): A.strict_load(model,path,expected_sha256=digest,state_key='base_model',strip_module_prefix=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main()
