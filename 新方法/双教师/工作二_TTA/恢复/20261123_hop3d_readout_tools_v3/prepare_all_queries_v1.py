"""Register all forty fixed queries as one stage batch after support selection completes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
PYTHON='/chencen005/users/duqifei/work2_recovery_20261118_v1/envs/pointcept/bin/python'
SEEDS=(20261106,20261107)


def need(value,message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--selection-attempt',type=int,default=1)
    a=p.parse_args()
    need(a.attempt>0 and a.selection_attempt>0,'positive attempts required')
    manifest_path=ROOT/'plans_v1/manifest.json'
    manifest_sha=sha(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    need(manifest_sha==(manifest_path.with_name('manifest.sha256')).read_text().strip(),'manifest identity changed')
    ledger_path=ROOT/'plans_v1/source_ledger.json'
    need(sha(ledger_path)==manifest['ledger_sha256'],'ledger identity changed')
    ledger=json.loads(ledger_path.read_text())
    need(len(ledger['entries'])==20 and set(ledger['entries'])==set(manifest['keys']),'all twenty registrations required')
    entry=ROOT/'tools_v1/hop3d_readout_run.py'
    entry_sha=sha(entry)
    need(entry_sha==manifest['tools']['hop3d_readout_run.py'],'query entry changed')
    selections={}
    for key in sorted(ledger['entries']):
        folder=ROOT/'runs'/('%s_select_s20261106_a%d'%(key,a.selection_attempt))
        seal_path=folder/'seal.json'
        seal=json.loads(seal_path.read_text())
        need((seal.get('status'),seal.get('stage'),seal.get('key'),seal.get('seed'))==
             ('complete','select',key,20261106),'support selection is incomplete: '+key)
        identity=seal.get('inputs',{})
        need(identity.get('manifest_sha256')==manifest_sha and
             identity.get('checkpoint_sha256')==ledger['entries'][key]['checkpoint_sha256'],
             'support selection identity mismatch: '+key)
        for relative,digest in seal['files'].items():
            member=Path(relative)
            need(not member.is_absolute() and '..' not in member.parts,'invalid sealed member')
            need(sha(folder/member)==digest,'support selection member changed: '+key+'/'+relative)
        selections[key]=(folder,sha(seal_path))
    items=[]
    for seed in SEEDS:
        for key in sorted(ledger['entries']):
            folder,seal_sha=selections[key]
            out=ROOT/'runs'/('%s_query_s%d_a%d'%(key,seed,a.attempt))
            need(not out.exists() and not out.is_symlink(),'existing query output retained: '+str(out))
            argv=[PYTHON,'-I','-B',str(entry),'--key',key,'--stage','query',
                  '--seed',str(seed),'--out-dir',str(out),'--gpu','7',
                  '--input-dir',str(folder),'--input-seal-sha256',seal_sha]
            items.append({'key':key,'seed':seed,
                          'argv':argv,'entry_sha256':entry_sha,'expected_output':str(out)})
    plan={'stage':'query','gpu':7,'items':items,'automatic_next_stage':False,
          'manifest_sha256':manifest_sha,'maximum_preexisting_mib':1024,
          'seeds':list(SEEDS),'registered_queries':40,'query_gt_read':False,
          'user_execution_preference':'whole batch then unified acceptance'}
    out=Path(a.out)
    need(out.is_absolute() and out.parent==ROOT/'plans_v1' and not out.exists(),'fresh plan required')
    with out.open('x',encoding='utf-8') as stream:
        json.dump(plan,stream,ensure_ascii=False,indent=2)
    print(json.dumps({'plan':str(out),'stage':'query','items':40,'gpu':7,'sha256':sha(out)},ensure_ascii=False))


if __name__=='__main__':
    main()
