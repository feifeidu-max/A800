"""Validate sealed support banks without accessing any dataset labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
SCPP_N={'scpp_k1_r1':3396,'scpp_k1_r2':3316,'scpp_k1_r3':3338,'scpp_k1_r4':3385,'scpp_k1_r5':3396,
        'scpp_k5_r1':3682,'scpp_k5_r2':3724,'scpp_k5_r3':3688,'scpp_k5_r4':3728,'scpp_k5_r5':3709}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--keys',required=True)
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    ledger=json.loads((ROOT/'plans_v1/source_ledger.json').read_text())
    keys=sorted(ledger['entries']) if a.keys=='all' else a.keys.split(',')
    rows=[]
    for key in keys:
        entry=ledger['entries'][key]
        folder=ROOT/'runs'/('%s_support_s20261106_a%d'%(key,a.attempt))
        seal=json.loads((folder/'seal.json').read_text())
        assert (seal['status'],seal['key'],seal['stage'],seal['seed'])==('complete',key,'support',20261106)
        for rel,digest in seal['files'].items():assert sha(folder/rel)==digest
        with np.load(str(folder/'bank.npz'),allow_pickle=False) as z:
            bank={k:z[k] for k in z.files}
        classes=entry['num_classes']
        n=len(bank['label'])
        assert bank['feat'].shape==(n,256) and bank['p0'].shape==(n,classes)
        assert np.isfinite(bank['feat']).all() and np.isfinite(bank['p0']).all()
        assert set(np.unique(bank['label']).tolist())==set(range(classes))
        pairs=list(zip(bank['scene'].tolist(),bank['point_id'].tolist()))
        triples=list(zip(bank['scene'].tolist(),bank['point_id'].tolist(),bank['label'].tolist()))
        assert len(pairs)==len(set(pairs)) and len(triples)==len(set(triples))
        expected=SCPP_N.get(key)
        if expected is not None and n!=expected:
            raise ValueError('geometric support-count mismatch for %s: %d vs %d'%(key,n,expected))
        rows.append({'key':key,'n':n,'expected_geometry_only_n':expected,'class_coverage':classes,
                     'duplicate_scene_point':0,'duplicate_scene_point_label':0,
                     'per_class_points':np.bincount(bank['label'].astype(np.int64),minlength=classes).tolist(),
                     'physical_groups':len(np.unique(bank['room'])),'bank_sha256':sha(folder/'bank.npz'),
                     'seal_sha256':sha(folder/'seal.json'),'finite_features':True,'query_gt_read':False})
    report={'status':'complete','keys':len(rows),'rows':rows,
            'source_model_features_expected_to_differ':True,'temperature_alpha_must_be_reselected':True,
            'query_gt_read':False}
    out=Path(a.out)
    assert out.parent==ROOT/'reports' and not out.exists()
    with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
