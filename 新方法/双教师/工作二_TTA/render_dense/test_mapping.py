"""N20 synthetic local CPU tests; --mapping points at the self-written module."""
import argparse
import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(); parser.add_argument("--mapping",required=True)
args,remaining=parser.parse_known_args()
spec=importlib.util.spec_from_file_location("n20_synthetic_mapping",args.mapping)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def empty():
    return np.full((480,640),-1,np.int64),np.zeros((480,640),bool)


class MappingTests(unittest.TestCase):
    def test01_rgb_pad_norm_channels_no_resize_no_mutation(self):
        rgb=np.empty((480,640,3),np.uint8); rgb[:]=[255,128,0]; before=rgb.copy()
        actual=m.preprocess(rgb)
        self.assertEqual(actual.shape,(1,3,490,644)); self.assertEqual(actual.dtype,np.float32)
        self.assertTrue(actual.flags.c_contiguous)
        mean=np.asarray([.485,.456,.406],np.float32); std=np.asarray([.229,.224,.225],np.float32)
        np.testing.assert_array_equal(actual[0,:,479,639],(np.asarray([255,128,0],np.float32)/255-mean)/std)
        np.testing.assert_array_equal(actual[0,:,0,640],-mean/std)
        np.testing.assert_array_equal(actual[0,:,480,0],-mean/std)
        np.testing.assert_array_equal(actual[0,:,489,643],-mean/std)
        np.testing.assert_array_equal(rgb,before)
        with self.assertRaisesRegex(ValueError,"uint8"): m.preprocess(rgb.astype(np.float32))
        with self.assertRaisesRegex(ValueError,"uint8"): m.preprocess(rgb[:479])

    def test02_patch_boundaries_row_major_and_last_pixel(self):
        owner,valid=empty(); pixels=[(0,0,8),(13,13,9),(0,14,10),(14,0,11),(14,14,12),(479,639,237894)]
        for v,u,p in pixels: owner[v,u]=p; valid[v,u]=True
        mapping=m.build_mapping(owner,valid)
        expected={8:0,9:0,10:1,11:46,12:47,237894:34*46+45}
        self.assertEqual(mapping["visible_point_id"].tolist(),sorted(expected))
        self.assertEqual(mapping["patch_index"].tolist(),[expected[k] for k in sorted(expected)])
        self.assertEqual(int(mapping["valid_pixel_count"]),6); self.assertEqual(int(mapping["valid_patch_count"]),5)
        self.assertEqual(int(mapping["padding_right"]),4); self.assertEqual(int(mapping["padding_bottom"]),10)
        self.assertEqual(int(mapping["grid_rows"])*int(mapping["grid_cols"]),1610)
        np.testing.assert_array_equal(mapping["pair_point_id"],mapping["visible_point_id"][mapping["pair_point_row"]])

    def test03_splat_duplicate_distinct_patch_weight_not_pixel_weight(self):
        owner,valid=empty(); owner[:10,:10]=42; valid[:10,:10]=True
        owner[0,14]=42; valid[0,14]=True; owner[14,0]=3; valid[14,0]=True
        mapping=m.build_mapping(owner,valid,num_points=100)
        np.testing.assert_array_equal(mapping["visible_point_id"],[3,42])
        np.testing.assert_array_equal(mapping["patch_offsets"],[0,1,3])
        np.testing.assert_array_equal(mapping["patch_index"],[46,0,1])
        np.testing.assert_array_equal(mapping["point_patch_count"],[1,2])
        self.assertEqual(int(mapping["valid_pixel_count"]),102); self.assertEqual(int(mapping["pair_count"]),3)
        tokens=np.zeros((1610,384),np.float32); tokens[0]=2; tokens[1]=10; tokens[46]=-7
        result=m.pool_tokens(tokens,mapping)
        np.testing.assert_array_equal(result[:,0],[-7,6])
        self.assertNotEqual(result[1,0],(100*2+10)/101)

    def test04_single_patch_alias_and_no_l2(self):
        owner,valid=empty(); owner[0,0]=91; owner[1,1]=4; valid[0,0]=valid[1,1]=True
        mapping=m.build_mapping(owner,valid,num_points=100)
        tokens=np.full((1610,384),17.25,np.float32); result=m.pool_tokens(tokens,mapping)
        np.testing.assert_array_equal(result,np.full((2,384),17.25,np.float32))
        self.assertEqual(int(mapping["single_patch_point_count"]),2)
        self.assertGreater(np.linalg.norm(result[0]),1.)
        self.assertEqual(int(mapping["patch_point_count"][0]),2)
        self.assertEqual(result.shape[0],2)  # Hidden point IDs are not zero-filled rows.

    def test05_holes_invalid_owner_type_shape_and_range(self):
        owner,valid=empty(); mapping=m.build_mapping(owner,valid)
        self.assertEqual(mapping["patch_offsets"].tolist(),[0]); self.assertEqual(int(mapping["valid_pixel_count"]),0)
        self.assertEqual(m.pool_tokens(np.zeros((1610,384),np.float32),mapping).shape,(0,384))
        owner[0,0]=0
        with self.assertRaisesRegex(ValueError,"valid"): m.build_mapping(owner,valid)
        owner[0,0]=-2
        with self.assertRaisesRegex(ValueError,"-1"): m.build_mapping(owner,valid)
        owner[0,0]=237895; valid[0,0]=True
        with self.assertRaisesRegex(ValueError,"range"): m.build_mapping(owner,valid)
        with self.assertRaisesRegex(ValueError,"boolean"): m.build_mapping(owner,valid.astype(np.uint8))
        with self.assertRaisesRegex(ValueError,"integer"): m.build_mapping(owner.astype(np.float64),valid)
        with self.assertRaisesRegex(ValueError,"shape"): m.build_mapping(owner[:479],valid[:479])

    def test06_float64_reference_mean_finite_and_input_no_mutation(self):
        rng=np.random.default_rng(127); owner,valid=empty()
        pixel=rng.choice(480*640,size=2000,replace=False); owner.flat[pixel]=rng.integers(0,41,size=len(pixel)); valid.flat[pixel]=True
        before_owner=owner.copy(); before_valid=valid.copy(); mapping=m.build_mapping(owner,valid,num_points=41)
        tokens=rng.normal(size=(1610,384)).astype(np.float32); before=tokens.copy(); result=m.pool_tokens(tokens,mapping)
        reference=[]
        for i in range(len(mapping["visible_point_id"])):
            patch=mapping["patch_index"][mapping["patch_offsets"][i]:mapping["patch_offsets"][i+1]]
            reference.append(tokens[patch].astype(np.float64).mean(0).astype(np.float32))
        np.testing.assert_array_equal(result,np.asarray(reference))
        np.testing.assert_array_equal(owner,before_owner); np.testing.assert_array_equal(valid,before_valid); np.testing.assert_array_equal(tokens,before)
        bad=tokens.copy(); bad[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"nonfinite"): m.pool_tokens(bad,mapping)
        with self.assertRaisesRegex(ValueError,"float32"): m.pool_tokens(tokens.astype(np.float64),mapping)

    def test07_independent_pair_reconstruction_and_npz_no_object(self):
        owner,valid=empty(); owner[3,5]=15; owner[20,30]=2; owner[21,31]=2; owner[20,45]=2; valid[:]=owner>=0
        mapping=m.build_mapping(owner,valid,num_points=20)
        reference=sorted(set((int(owner[v,u]),int(v//14*46+u//14)) for v,u in zip(*np.nonzero(valid))))
        self.assertEqual(list(zip(mapping["pair_point_id"].tolist(),mapping["pair_patch_index"].tolist())),reference)
        self.assertTrue(all(isinstance(v,np.ndarray) and v.dtype.kind!="O" for v in mapping.values()))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"synthetic_mapping.npz"; np.savez(path,**mapping)
            with np.load(path,allow_pickle=False) as z:
                for k,v in mapping.items(): np.testing.assert_array_equal(z[k],v)
        self.assertEqual(list(inspect.signature(m.build_mapping).parameters),["owner_id","valid","num_points"])
        self.assertEqual(list(inspect.signature(m.pool_tokens).parameters),["tokens","mapping"])

    def test08_reject_duplicate_unsorted_or_broken_csr(self):
        owner,valid=empty(); owner[0,0]=5; owner[0,14]=5; valid[:]=owner>=0
        mapping=m.build_mapping(owner,valid); tokens=np.zeros((1610,384),np.float32)
        duplicate={k:v.copy() for k,v in mapping.items()}; duplicate["patch_index"][:]=0
        with self.assertRaisesRegex(ValueError,"distinct"): m.pool_tokens(tokens,duplicate)
        broken={k:v.copy() for k,v in mapping.items()}; broken["patch_offsets"][-1]=1
        with self.assertRaisesRegex(ValueError,"CSR"): m.pool_tokens(tokens,broken)
        unsorted={k:v.copy() for k,v in mapping.items()}; unsorted["patch_index"]=unsorted["patch_index"][::-1].copy()
        with self.assertRaisesRegex(ValueError,"sorted"): m.pool_tokens(tokens,unsorted)


if __name__=="__main__":
    unittest.main(argv=[__file__]+remaining,verbosity=2)
