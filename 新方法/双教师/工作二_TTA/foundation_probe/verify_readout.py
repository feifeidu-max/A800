#!/usr/bin/env python3
"""Independent saved B2 audit. Never import producer, refit, or regenerate query predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
START=time.monotonic()
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="4"
os.environ["CUDA_VISIBLE_DEVICES"]="";sys.dont_write_bytecode=True
if hasattr(os,"sched_getaffinity"):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
def expire(_s,_f):raise TimeoutError("115-second independent audit deadline")
signal.signal(signal.SIGALRM,expire);signal.alarm(115)
import numpy as np

ROOT=Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107')
RUN=ROOT/'runs/readout';B1=ROOT/'runs/features'
SEL=Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
BANK,DEV=SEL/'bank',SEL/'dev'
SCENES=('scene0392_00','scene0181_01','scene0276_00','scene0445_01','scene0336_01','scene0656_01','scene0617_00')
MODELS=(('external','ncc'),('external','ridge'),('source','ncc'),('source','ridge'))
BETAS=(.1,.3,.5);TEMPS=(.25,.5,1.,2.,4.);SEED=20261107
FIXED={RUN/'summary.json':'6a9b41afad41ffcde2cd5e66a25a4a397b37f7f06e3df31122e454837a5c1254',
       RUN/'prediction_seal.json':'423accb2abd8ef5c51f9612a3eccc038763ae8bc2cc9fcdc4c71123382693328',
       B1/'manifest.json':'5eabc501c4cd72f1fd38df0bb1ff5291db777306374ee11645212debab84689f',
       BANK/'manifest.json':'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
       BANK/'control_memory.npz':'0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
       DEV/'run.json':'329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
       SEL/'selection/summary.json':'219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643'}
SOURCES={'readout_probe.py':'ffa3211fcfc7ccfb8872c99f519812be733cfed3472d56c8d969c7cd8fb9953a',
         'test_readout.py':'616f2dcb871cb47caabfedcf2cee3a656b8d6664d2bd11f32e343d94af8316be'}
REPORT={'status':'running','purpose':'independent_saved_B2_evaluation_and_OOF_calibration_audit',
        'producer_imported':False,'models_refit':False,'query_predictions_regenerated':False,'gpu_used':False,
        'locked_val_read':False,'B1_244_scene_reaudit':False,'method_success':False,'formal_eligible':False,
        'checks':[],'hashes':{},'OOF':{},'scope_limitations':[
            'No OOF refit: verifies exact held-room roster/class counts, fold-only class-room weights/scaler statistics and saved pooled-score NLL. Saved OOF scores are not regenerated; per-fold fitted coefficients are not stored.',
            'Predictions-before-GT supported by global seal, exact artifacts and reviewed producer order; saved artifacts are not a dynamic information-flow trace.',
            'B1 accepted manifest/root identity reused; no repeated 244-scene cache or geometry audit.',
            'Old strong reference recomputed from its hash-bound saved confusion matrix, not regenerated old predictions.'
        ]}
STAMPS={};HASHED={}
def ck(name,condition,detail=None):
    row={'name':name,'passed':bool(condition)}
    if detail is not None:row['detail']=detail
    REPORT['checks'].append(row)
    if not condition:raise ValueError(name)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def bind(path,want):
    path=Path(path);key=str(path)
    if key in HASHED:ck('repeat_hash_binding:'+key,HASHED[key]==want);return
    a=path.stat();actual=sha(path);b=path.stat()
    ck('sha:'+key,actual==want and (a.st_size,a.st_mtime_ns)==(b.st_size,b.st_mtime_ns))
    HASHED[key]=actual;REPORT['hashes'][key]=actual;STAMPS[key]=(b.st_size,b.st_mtime_ns)
def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def npz(path,fields=None,exact=False):
    with np.load(path,allow_pickle=False) as f:
        ck('npz_schema:'+str(path),len(f.files)==len(set(f.files)) and (fields is None or (set(f.files)==set(fields) if exact else set(fields)<=set(f.files))))
        return {k:f[k] for k in (f.files if fields is None else fields)}
def same(a,b):return np.array_equal(np.asarray(a),np.asarray(b))
def close(a,b,atol=1e-10):
    a,b=np.asarray(a),np.asarray(b)
    return a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,atol=atol,rtol=1e-9)
def metric(cm):
    hits=np.diag(cm)[:12];targets=cm.sum(1);pred=cm.sum(0);u=targets[:12]+pred[:12]-hits
    iou=np.zeros(12);mask=u>0;iou[mask]=100.*hits[mask]/u[mask]
    return dict(macro_iou=float(iou.mean()),class_iou=iou.tolist(),classes_present=bool(np.all(targets[:12]>0)),target_counts=targets[:12].tolist(),prediction_counts=pred.tolist())
def met_equal(saved,m):return all(close(saved[k],v) for k,v in m.items())
def room_weights(labels,rooms):
    # Explicit per-class/per-room construction, independent of producer vectorization.
    w=np.zeros(len(labels));class_rooms={}
    for c in range(57):
        mask=labels==c;names=np.unique(rooms[mask]);ck('weight_class_present',len(names)>0)
        class_rooms[c]=len(names)
        for r in names:
            take=mask&(rooms==r);w[take]=1./(57*len(names)*int(take.sum()))
    return w,class_rooms

def l2(a):
    a=np.asarray(a,dtype=np.float64);norm=np.sqrt(np.sum(a*a,axis=1))
    out=np.zeros_like(a);v=norm>1e-12;out[v]=a[v]/norm[v,None];return out

def verify_oof(seal,summary,manifest):
    control=npz(BANK/'control_memory.npz',('feat','label','scene','point_id','coord'))
    ext_path=B1/'support_sonata.npz';bind(ext_path,manifest['support_sonata_sha256'])
    external=npz(ext_path,('feat','label','scene','point_id','coord'),True)
    for k in ('label','scene','point_id','coord'):ck('OOF_support_identity:'+k,control[k].dtype==external[k].dtype and same(control[k],external[k]))
    labels=control['label'];rooms=np.asarray([str(s)[:9] for s in control['scene']]);unique=np.unique(rooms)
    ck('191_physical_rooms_237_scans_7135rows',len(unique)==191 and len(np.unique(control['scene']))==237 and len(labels)==7135
       and same(np.unique(labels),np.arange(57)) and not set(unique)&{s[:9] for s in SCENES})
    w,_=room_weights(labels,rooms)
    ck('weights_class_mass',close(np.bincount(labels,weights=w,minlength=57),np.full(57,1/57)) and close(w.sum(),1.))
    saved=npz(RUN/'support_oof.npz',('scores','label','scene','point_id','weight','held_room','center','scale','lambda_absolute','train_class_counts'),True)
    ck('OOF_saved_identity',all(same(saved[k],control[k]) for k in ('label','scene','point_id')) and same(saved['held_room'],unique)
       and saved['scores'].shape==(4,7135,57) and np.isfinite(saved['scores']).all() and close(saved['weight'],w))
    ck('OOF_fold_shapes',saved['center'].shape==(191,2,256) and saved['scale'].shape==saved['lambda_absolute'].shape==(191,2)
       and saved['train_class_counts'].shape==(191,57))
    z=[];projection_error={}
    for rep,width,blocks,raw in [('external',1088,(192,384,512),external['feat']),('source',256,(256,),control['feat'])]:
        d=npz(RUN/'projection'/(rep+'.npz'),('matrix','seed','blocks'),True);a=d['matrix']
        ck('projection_schema:'+rep,a.shape==(width,256) and a.dtype==np.float64 and np.isfinite(a).all() and int(d['seed'])==SEED and same(d['blocks'],blocks))
        q,r=np.linalg.qr(np.random.RandomState(SEED).normal(size=(width,256)),mode='reduced');q*=np.where(np.diag(r)<0,-1.,1.)
        err=float(np.max(np.abs(a-q)));projection_error[rep]=err
        ck('projection_seed_and_orthogonality:'+rep,close(a,q,1e-12) and close(a.T@a,np.eye(256),1e-12))
        parts=[];offset=0
        for b in blocks:parts.append(l2(raw[:,offset:offset+b]));offset+=b
        z.append(l2(np.concatenate(parts,axis=1)@a))
    centers_error=scales_error=penalties_error=0.;fold_weights=[]
    for i,held in enumerate(unique):
        train=rooms!=held;test=~train
        ck('OOF_heldroom_counts:'+str(held),test.any() and not set(rooms[train])&{str(held)} and same(saved['train_class_counts'][i],np.bincount(labels[train],minlength=57)))
        fw,counts=room_weights(labels[train],rooms[train])
        ck('OOF_fold_class_weight:'+str(held),close(np.bincount(labels[train],weights=fw,minlength=57),np.full(57,1/57)))
        fold_weights.append({'held_room':str(held),'held_rows':int(test.sum()),'train_rows':int(train.sum()),
                             'weight_sha256':hashlib.sha256(fw.tobytes()).hexdigest(),'class_room_counts':[counts[c] for c in range(57)]})
        for rep,x in enumerate(z):
            center=np.sum(fw[:,None]*x[train],axis=0)
            variance=float(np.sum(fw*np.sum((x[train]-center)**2,axis=1))/256)
            scale=max(np.sqrt(variance),1e-6)
            trace=float(np.sum(fw*np.sum(((x[train]-center)/scale)**2,axis=1)))
            penalty=.1*trace/256
            centers_error=max(centers_error,float(np.max(np.abs(center-saved['center'][i,rep]))))
            scales_error=max(scales_error,abs(scale-saved['scale'][i,rep]));penalties_error=max(penalties_error,abs(penalty-saved['lambda_absolute'][i,rep]))
            ck('OOF_fold_scaler:'+str(held)+':'+str(rep),close(center,saved['center'][i,rep]) and close(scale,saved['scale'][i,rep]) and trace>0 and close(penalty,saved['lambda_absolute'][i,rep]))
    calibration=[]
    for j,s in enumerate(saved['scores']):
        losses=[]
        for t in TEMPS:
            a=s/t;mx=a.max(axis=1);loss=mx+np.log(np.exp(a-mx[:,None]).sum(axis=1))-a[np.arange(len(labels)),labels]
            losses.append(float(np.sum(w*loss)))
        chosen=TEMPS[min(range(5),key=lambda i:(losses[i],i))]
        pred=s.argmax(1);cm=np.zeros((57,57),dtype=np.int64);balanced=np.zeros((57,57))
        np.add.at(cm,(labels,pred),1);np.add.at(balanced,(labels,pred),w)
        actual=dict(T=chosen,balanced_nll=losses,cm=cm.tolist(),balanced_cm=balanced.tolist(),
                    class_accuracy=(100*np.diag(cm)/cm.sum(1)).tolist(),balanced_class_accuracy=(5700*np.diag(balanced)).tolist(),
                    balanced_macro_accuracy=float(100*np.trace(balanced)))
        for name,record in [('seal',seal['calibration'][j]),('summary',summary['support_oof'][j])]:
            ck('OOF_temperature_NLL_'+name+':'+str(j),all(close(record[k],v) for k,v in actual.items()))
        calibration.append(actual)
        model=npz(RUN/'models'/('_'.join(MODELS[j])+'.npz'))
        ck('readout_model_T:'+str(j),float(model['T'])==chosen and str(model['kind'])==MODELS[j][1] and model['coef'].shape==(256,57)
           and model['intercept'].shape==(57,) and np.isfinite(model['coef']).all() and np.isfinite(model['intercept']).all())
        # Verify saved normal equations/statistics only. No solve()/refit or scores regeneration.
        rep=j//2
        if j%2:
            center=w@z[rep];scale=max(np.sqrt(float(w@np.sum((z[rep]-center)**2,axis=1)/256)),1e-6)
            penalty=.1*np.trace(model['gram'][:256,:256])/256
            a=np.concatenate([model['coef'],model['intercept'][None]],axis=0)
            system=model['gram']+np.diag(np.r_[np.full(256,penalty),0.])
            residual=float(np.max(np.abs(system@a-model['rhs'])))
            ck('saved_ridge_normal_equation:'+str(j),close(center,model['center']) and close(scale,model['scale'])
               and close(penalty,model['lambda_absolute']) and model['gram'].shape==(257,257) and model['rhs'].shape==(257,57)
               and residual<1e-8)
        else:
            ck('saved_NCC_normalization:'+str(j),model['class_mean'].shape==(57,256)
               and close(model['coef'],l2(model['class_mean']).T) and same(model['intercept'],np.zeros(57)))
    REPORT['OOF']={'rooms':191,'rows':7135,'fold_weights_recomputed':True,'fold_center_max_abs_error':centers_error,
                   'fold_scale_max_abs_error':scales_error,'fold_penalty_max_abs_error':penalties_error,
                   'projection_max_abs_error':projection_error,'calibration_recomputed':calibration,'folds':fold_weights,
                   'fold_model_coefficients_refit':False,'saved_OOF_scores_regenerated':False}
    return calibration

def verify():
    # Verify complete pre-GT seal and fixed roots before opening this audit's dev GT.
    for p in (RUN/'summary.json',RUN/'prediction_seal.json',B1/'manifest.json',BANK/'manifest.json',BANK/'control_memory.npz',DEV/'run.json'):bind(p,FIXED[p])
    summary,seal,manifest,bank,dev=[js(p) for p in (RUN/'summary.json',RUN/'prediction_seal.json',B1/'manifest.json',BANK/'manifest.json',DEV/'run.json')]
    expected={'support_oof.npz','projection/external.npz','projection/source.npz'}|{'models/'+'_'.join(m)+'.npz' for m in MODELS}
    expected|={'scores/'+s+'/'+'_'.join(m)+'.npz' for s in SCENES for m in MODELS}|{'predictions/'+s+'.npz' for s in SCENES}
    ck('42_exact_preGT_artifacts',len(expected)==42 and set(seal['artifact_sha256'])==expected and set(summary['artifact_sha256'])==expected|{'evaluation.npz'})
    ck('fixed_protocol_seal',seal['predictions_before_GT'] is True and seal['scenes']==list(SCENES) and seal['predictions_per_scene']==16
       and seal['models']==[list(m) for m in MODELS] and seal['betas']==list(BETAS) and seal['temperatures']==list(TEMPS) and seal['pure_diagnostics_only'] is True)
    ck('B1_previously_accepted_identity',summary['B1_manifest_sha256']==FIXED[B1/'manifest.json'] and summary['B1_identity']==manifest['identity']
       and manifest['completed'] is True and manifest['B2_allowed'] is True and manifest['scenes_completed']==244)
    ck('source_bank_dev_identity',bank['model_sha256_before']==bank['model_sha256_after']==dev['model_sha256_before']==dev['model_sha256_after']==dev['identity']['model_sha256'])
    ck('fixed_source_SHA',seal['source_sha256']==summary['source_sha256']==SOURCES)
    for n,h in SOURCES.items():bind(ROOT/'code'/n,h)
    for rel,digest in seal['artifact_sha256'].items():
        ck('seal_summary_hash:'+rel,summary['artifact_sha256'][rel]==digest);bind(RUN/rel,digest)
    bind(RUN/'evaluation.npz',summary['artifact_sha256']['evaluation.npz'])
    target_paths={str(DEV/'evaluator'/('targets_'+s+'.npz')) for s in SCENES}
    ck('no_targets_in_preGT_inputs',not set(seal['input_sha256'])&target_paths and str(SEL/'selection/summary.json') not in seal['input_sha256'])
    ck('evaluation_only_inputs_added',set(summary['input_sha256'])==set(seal['input_sha256'])|target_paths|{str(SEL/'selection/summary.json')}
       and all(summary['input_sha256'][p]==h for p,h in seal['input_sha256'].items()))
    for p,h in FIXED.items():
        if p!=SEL/'selection/summary.json' and p not in (RUN/'summary.json',RUN/'prediction_seal.json'):
            ck('seal_root_binding:'+str(p),seal['input_sha256'][str(p)]==h)
    calibration=verify_oof(seal,summary,manifest)
    REPORT['preGT_artifacts_verified']=42;REPORT['OOF_complete_before_dev_target_read_s']=time.monotonic()-START
    cms=np.zeros((7,17,57,57),dtype=np.int64);changes=np.zeros((7,16,3,12),dtype=np.int64);dev_scores={}
    for si,s in enumerate(SCENES):
        cp=DEV/'scenes'/s/'commit.json';bind(cp,dev['scene_commit_sha256'][s]);commit=js(cp)
        ck('dev_identity:'+s,commit['scene']==s and commit['status']=='committed' and commit['identity_sha256']==dev['identity_sha256']
           and set(commit['evaluator_files'])=={'evaluator/targets_'+s+'.npz'})
        pred=npz(RUN/'predictions'/(s+'.npz'),('point_id','baseline','predictions'),True);n=len(pred['point_id'])
        ck('16prediction_index_domain:'+s,pred['predictions'].shape==(16,n) and pred['baseline'].shape==(n,) and same(pred['point_id'],np.arange(n))
           and pred['predictions'].dtype.kind in 'iu' and np.all((pred['predictions']>=0)&(pred['predictions']<57)))
        old_source=DEV/'scenes'/s/'predictions.npz';bind(old_source,commit['files']['predictions.npz'])
        source=npz(old_source,('point_id','baseline'),True)
        ck('source_unchanged:'+s,same(source['point_id'],pred['point_id']) and same(source['baseline'],pred['baseline']))
        # Hash all saved score files before GT; inspect shape/T/finiteness without generating predictions.
        b1row=manifest['commits'][s];b1commit_path=B1/b1row['directory']/'commit.json'
        # Read only already-hash-bound small B1 dev metadata, no large B1 feature reread.
        bind(b1commit_path,b1row['commit_sha256']);grid_n=js(b1commit_path)['mapping']['grid_points']
        dev_scores[s]=[]
        for j,m in enumerate(MODELS):
            score=npz(RUN/'scores'/s/('_'.join(m)+'.npz'),('scores','T','axis'),True)
            a=score['scores'];axis='grid' if j<2 else 'raw';wanted=grid_n if j<2 else n
            ck('score_schema_T:'+s+':'+str(j),a.shape==(wanted,57) and a.dtype==np.float64 and np.isfinite(a).all()
               and float(score['T'])==calibration[j]['T'] and str(score['axis'])==axis)
            diag=summary['candidate_diagnostics'][s][j]
            ck('score_diagnostics:'+s+':'+str(j),diag['model']==list(m) and diag['axis']==axis and diag['T']==calibration[j]['T']
               and close(diag['score_min'],a.min()) and close(diag['score_max'],a.max()) and close(diag['score_std'],a.std()))
            dev_scores[s].append({'model':list(m),'shape':list(a.shape),'T':float(score['T']),'axis':axis})
            del score,a
        target_path=DEV/'evaluator'/('targets_'+s+'.npz');want=commit['evaluator_files']['evaluator/targets_'+s+'.npz']
        ck('target_summary_hash:'+s,summary['input_sha256'][str(target_path)]==want);bind(target_path,want)
        target=npz(target_path,('point_id','target'),True);y=target['target'];valid=y>=0
        ck('authorized_base_target:'+s,same(target['point_id'],pred['point_id']) and y.dtype.kind in 'iu' and np.all((y>=-1)&(y<12)))
        truth=y[valid].astype(np.int64);p=np.vstack([pred['baseline'],pred['predictions']])[:,valid];correct=p==truth[None,:]
        for b in range(17):np.add.at(cms[si,b],(truth,p[b]),1)
        for b in range(16):
            masks=((~correct[0])&correct[b+1],correct[0]&(~correct[b+1]),(~correct[0])&(~correct[b+1])&(p[0]!=p[b+1]))
            for t,mask in enumerate(masks):changes[si,b,t]=np.bincount(truth[mask],minlength=12)
        ck('base_counts:'+s,cms[si,0].sum(1)[:12].tolist()==commit['base_counts'])
        print('[verify B2]',si+1,'/7',s,flush=True)
    evaluation=npz(RUN/'evaluation.npz',('cm','changes','scenes'),True)
    ck('all119_CM_exact',same(cms,evaluation['cm']) and same(evaluation['scenes'],SCENES))
    ck('all112_per_scene_class_changes_exact',same(changes,evaluation['changes']))
    total=cms.sum(0);mods=changes.sum(0);baseline=metric(total[0]);ck('baseline_summary',met_equal(summary['baseline'],baseline) and same(summary['baseline']['cm'],total[0]))
    rows=[];pure=[]
    ck('12fusion4pure_index_split',[r['index'] for r in summary['results']]==list(range(12)) and [r['index'] for r in summary['pure_diagnostics']]==list(range(12,16)))
    for i in range(16):
        model=i//3 if i<12 else i-12;rep,kind=MODELS[model];beta=BETAS[i%3] if i<12 else 1.
        met=metric(total[i+1]);rec=dict(index=i,representation=rep,readout=kind,beta=beta,**met)
        rec.update(delta_macro_iou=met['macro_iou']-baseline['macro_iou'],net_corrected=int(mods[i,0].sum()-mods[i,1].sum()),
                   corrected=mods[i,0].tolist(),damaged=mods[i,1].tolist(),wrong_to_wrong=mods[i,2].tolist())
        saved=summary['results'][i] if i<12 else summary['pure_diagnostics'][i-12]
        ck('result_index_metrics:'+str(i),all(saved[k]==rec[k] for k in ('index','representation','readout','beta')) and met_equal(saved,met)
           and close(saved['delta_macro_iou'],rec['delta_macro_iou']) and saved['net_corrected']==rec['net_corrected']
           and all(same(saved[k],rec[k]) for k in ('corrected','damaged','wrong_to_wrong')) and same(saved['cm'],total[i+1]))
        for si,s in enumerate(SCENES):
            v=saved['per_scene'][s]
            ck('scene_metrics:'+str(i)+':'+s,met_equal(v,metric(cms[si,i+1])) and met_equal(v['source'],metric(cms[si,0]))
               and all(same(v[k],changes[si,i,t]) for t,k in enumerate(('corrected','damaged','wrong_to_wrong'))))
        (rows if i<12 else pure).append(rec)
    oldpath=SEL/'selection/summary.json';bind(oldpath,FIXED[oldpath]);old=js(oldpath)
    ck('old_reference_identity',old['cache_run_sha256']==FIXED[DEV/'run.json'] and old['bank_manifest_sha256']==FIXED[BANK/'manifest.json'] and old['best_strong_simple']=='control_mean_margin')
    ref=old['frozen_outputs']['control_mean_margin'];oldcm=np.asarray(ref['base12']['cm']);pad=np.zeros((57,57),dtype=np.int64);pad[:12]=oldcm
    oldmet=metric(pad);ck('old_reference_CM_recompute',close(oldmet['macro_iou'],ref['base12']['macro_iou']) and same(ref['base12']['baseline']['cm'],total[0][:12]))
    ck('summary_old_reference',summary['old_strong_control']['frozen_result']==ref and summary['old_strong_control']['sha256']==FIXED[oldpath] and summary['old_strong_control']['used_for_parameter_selection'] is False)
    def choose(rep):
        pool=[r for r in rows if r['representation']==rep];safe=[r for r in pool if r['delta_macro_iou']>0 and r['net_corrected']>=0 and r['classes_present']]
        eligible=safe if safe else pool if rep=='source' else []
        return sorted(eligible,key=lambda r:(-r['macro_iou'],r['beta'],r['readout']=='ridge'))[0] if eligible else None
    ext,control=choose('external'),choose('source')
    decision={'decision':'stop_B2','external_index':ext['index'] if ext else None,'matched_control_index':control['index'],
              'matched_control_safe':control['delta_macro_iou']>0 and control['net_corrected']>=0,'method_success':False,'formal_eligible':False,'unlock_locked_validation':False}
    gates={'external_safe':ext is not None}
    if ext is None:decision['reason']='no safe external fusion'
    else:
        diag=np.trace(cms,axis1=2,axis2=3);net=diag[:,ext['index']+1]-diag[:,control['index']+1]
        gates.update(exceeds_matched_control=ext['macro_iou']>control['macro_iou'],five_of_seven_net_positive=int((net>0).sum())>=5,not_below_old_strong=ext['macro_iou']>=oldmet['macro_iou'])
        passes=all(gates.values());best_pure=sorted(pure[:2],key=lambda r:(-r['macro_iou'],r['index']))[0];above=ext['macro_iou']>best_pure['macro_iou']
        decision.update(decision='continue_information_research_not_success' if passes else 'stop_B2',scene_net_vs_matched_control=net.tolist(),
                        scenes_positive_vs_matched_control=int((net>0).sum()),exceeds_matched_control=gates['exceeds_matched_control'],not_below_old_strong=gates['not_below_old_strong'],
                        best_external_pure_index=best_pure['index'],fusion_above_best_external_pure=above,
                        pure_relation='fusion above pure external on reused development set' if above else 'fusion not above pure external on reused development set',
                        complementarity_interpretation='conditional signal on reused development set; not formal success' if passes and above else 'not established')
    ck('fixed_scientific_gates_and_decision',all(summary.get(k)==v for k,v in decision.items()))
    run=js(RUN/'run.json');ck('terminal_run',summary['status']==run['status']=='completed' and run['decision']==decision['decision'])
    for p,stamp in STAMPS.items():
        st=Path(p).stat();ck('stable:'+Path(p).name,(st.st_size,st.st_mtime_ns)==stamp)
    REPORT.update(status='passed',artifact_hashes_preGT_verified=42,full_confusion_matrices_verified=119,per_scene_candidate_change_tensors_verified=112,
                  source_model_unchanged=True,scientific_decision=decision,scientific_gates=gates,results=rows,pure_diagnostics=pure,
                  old_strong_macro=oldmet['macro_iou'],score_schemas=dev_scores,cm=cms.tolist(),changes=changes.tolist())

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output)
    if out.parent.resolve()!=(ROOT/'runs/audits').resolve() or out.exists():raise SystemExit('new runs/audits JSON required')
    out.parent.mkdir(parents=True,exist_ok=True);REPORT['script_sha256']=sha(Path(__file__).resolve());rc=0
    try:verify()
    except Exception as e:REPORT.update(status='budget_exhausted' if isinstance(e,TimeoutError) else 'failed',error=type(e).__name__+': '+str(e));rc=1
    finally:
        signal.alarm(0);REPORT['runtime']={'elapsed_seconds':time.monotonic()-START,'wall_limit_seconds':120,'cpu_threads':4,'cpu_affinity':sorted(os.sched_getaffinity(0)),'exit_code':rc}
        with out.open('x',encoding='utf-8') as f:json.dump(REPORT,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        print(json.dumps({'status':REPORT['status'],'checks':len(REPORT['checks']),'seconds':REPORT['runtime']['elapsed_seconds'],'error':REPORT.get('error'),'decision':REPORT.get('scientific_decision',{}).get('decision'),'output':str(out)},ensure_ascii=False))
    raise SystemExit(rc)
