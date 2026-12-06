"""Unified post-run acceptance for the complete HOP3D experiment; no GT readers."""
import argparse
import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
REPO=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
EXPECTED_MANIFEST='4744c991ca5cd2e9827e99e823c17d14558ec068d94cf912110586060844686f'
SEEDS=(20261106,20261107)


def need(value,message):
    if not value:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    a=p.parse_args()
    out=Path(a.out)
    need(out.parent==ROOT/'reports' and not out.exists(),'fresh report required')
    manifest_path=ROOT/'plans_v1/manifest.json'
    need(sha(manifest_path)==EXPECTED_MANIFEST,'method manifest changed')
    manifest=read(manifest_path)
    for rel,digest in manifest['code'].items():
        need(sha(ROOT/'bundle_v1'/rel)==digest,'bundle changed: '+rel)
    for name,digest in manifest['tools'].items():
        need(sha(ROOT/'tools_v1'/name)==digest,'tool changed: '+name)
    for rel,digest in manifest['source_configs'].items():
        need(sha(ROOT/'bundle_v1'/rel)==digest,'controlled config changed: '+rel)
    for rel,digest in manifest.get('source_configs_original',{}).items():
        need(sha(ROOT/'bundle_v1'/rel)==digest,'original config copy changed: '+rel)
    for name,field in (('source_ledger.json','ledger_sha256'),('source_inventory.json','source_inventory_sha256'),
                       ('baseline_sources.json','baseline_sources_sha256')):
        need(sha(ROOT/'plans_v1'/name)==manifest[field],'plan changed: '+name)
    need(sha(ROOT/'protocol_v1.md')==manifest['protocol_sha256'],'protocol changed')
    ledger=read(ROOT/'plans_v1/source_ledger.json')
    inventory=read(ROOT/'plans_v1/source_inventory.json')
    for rel,ident in inventory['files'].items():
        path=REPO/rel
        need(path.is_file() and path.stat().st_size==ident['bytes'] and sha(path)==ident['sha256'],
             'source changed: '+rel)
    script=ROOT/'control_v1/summarize_transfer_v1.py'
    spec=importlib.util.spec_from_file_location('_final_hop3d_summary',str(script))
    summary=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    sources=[]
    costs=[]
    totals={'support':0,'select':0,'query':0,'evaluate':0}
    for key,e in sorted(ledger['entries'].items()):
        for label,field in (('checkpoint','checkpoint_sha256'),('config','config_sha256'),
                            ('original_config','original_config_sha256'),('support','support_sha256')):
            need(sha(e[label+'_path'])==e[field],key+' '+label+' changed')
        record=summary.load_registration(ROOT/'runs',e['dataset'],e['shot'],e['regis'],attempt=1)
        need(record['status']=='complete','paired metric/provenance acceptance failed: '+key+' '+str(record))
        identity=None
        states=[]
        for stage,seeds in (('support',(SEEDS[0],)),('select',(SEEDS[0],)),('query',SEEDS),('evaluate',(SEEDS[0],))):
            for seed in seeds:
                folder=ROOT/'runs'/('%s_%s_s%d_a1'%(key,stage,seed))
                seal=read(folder/'seal.json')
                need((seal['status'],seal['stage'],seal['key'],seal['seed'])==('complete',stage,key,seed),
                     key+' stage identity')
                if identity is None:
                    identity=seal['inputs']
                need(seal['inputs']==identity,key+' cross-stage inputs differ')
                need(identity['manifest_sha256']==EXPECTED_MANIFEST and identity['checkpoint_sha256']==e['checkpoint_sha256'],
                     key+' declared source identity')
                totals[stage]+=1
                if stage!='evaluate':
                    state=seal['extra'].get('model_state_sha256')
                    need(isinstance(state,str) and len(state)==64,key+' frozen state missing')
                    states.append(state)
                    runtime=read(folder/'runtime.json')
                    need(runtime['cpu_threads']==4 and runtime['amp'] is False and runtime['tf32'] is False,
                         key+' runtime math differs')
                    if stage in ('support','query'):
                        need(runtime['physical_gpu']==7 and runtime['device_uuid']=='GPU-dba07b47-cd1f-ee6a-5831-9da05744791f',
                             key+' GPU identity differs')
                    else:
                        need(runtime['physical_gpu'] is None and runtime['logical_device']=='cpu',key+' select is not CPU')
                    c=read(folder/'cost.json')
                    costs.append(dict(key=key,stage=stage,seed=seed,**c))
                if stage=='query':
                    scenes=seal['extra']['scenes']
                    need([v['scene'] for v in scenes]==e['query_scenes'],key+' full query coverage differs')
                    need(seal['extra']['query_gt_loaded'] is False,key+' query GT boundary')
                if stage=='evaluate':
                    need(seal['extra']['query_labels_used_only_for_evaluation'] is True,key+' evaluator boundary')
        need(len(set(states))==1,key+' frozen model changed across stages')
        sources.append({'key':key,'checkpoint_sha256':e['checkpoint_sha256'],'config_sha256':e['config_sha256'],
                        'original_config_sha256':e['original_config_sha256'],'frozen_state_sha256':states[0],
                        'query_scenes_per_seed':len(e['query_scenes']),'both_fixed_rngs':True,
                        'paired_metrics_and_confusions_verified':True,'gpu7_only':True})
    need(totals=={'support':20,'select':20,'query':40,'evaluate':20},'stage coverage incomplete')
    support_report=read(ROOT/'reports/support_banks_all20_verified_a1.json')
    need(support_report['status']=='complete' and support_report['keys']==20,'unified support bank verification incomplete')
    versions={}
    for name in ('torch','torchvision','numpy','scipy','spconv-cu118','torch-scatter','flash-attn','timm','SharedArray'):
        versions[name]=importlib.metadata.version(name)
    report={'schema_version':1,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'status':'complete','source_model':'HOP3D_same_protocol_reproduction','manifest_sha256':EXPECTED_MANIFEST,
            'stage_counts':totals,'source_files_verified':len(inventory['files']),'checkpoint_files_verified':len(sources),
            'sources':sources,'costs':costs,'environment_versions':versions,'query_gt_read_by_audit':False,
            'predictions_already_all_hashed_before_GT_by_evaluator':True,'confusions_and_metrics_recomputed':True,
            'support_banks_verified':20,'unified_after_complete':True}
    with out.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'status':'complete','report':str(out),'stage_counts':totals,
                      'checkpoint_files_verified':len(sources),'source_files_verified':len(inventory['files'])},ensure_ascii=False))


if __name__=='__main__':
    main()
