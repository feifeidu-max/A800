import os, json, time, hashlib, resource
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
import numpy as np
from pathlib import Path
root=Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_proposal_20261106/runs/probe')
seal=json.loads((root/'prediction_seal.json').read_text())
started=time.monotonic()
for scene in seal['scenes']:
    rel='scenes/'+scene+'/predictions.npz'
    path=root/rel
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    assert h.hexdigest()==seal['artifacts'][rel]
    selection_rel='scenes/'+scene+'/selection.json'
    raw=(root/selection_rel).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==seal['artifacts'][selection_rel]
    sel=json.loads(raw)
    with np.load(path,allow_pickle=False) as f:
        ids=f['candidate_ids']; graph=f['conflict']; u=f['main_U']; rho=f['main_rho']; g=f['main_g']; b=f['main_b']; delta=f['main_delta']; reward=f['main_reward']; n=f['main_n']; q=f['main_q']
    k=len(ids)
    chosen_ids=sel['greedy_initial_ids']; chosen=np.array([i for i,v in enumerate(ids) if int(v) in chosen_ids],dtype=int)
    available=np.array([i for i in range(k) if i not in set(chosen.tolist())],dtype=int)
    blocks={int(i):set(chosen[graph[i,chosen]].tolist()) for i in available}
    sums=lambda values:float(u[list(values)].sum()) if len(values) else 0.0
    singles=[float(u[i])-sums(blocks[int(i)]) for i in available]
    pairs=[]; positive_pairs=[]; shared_pairs=[]; shared_details=[]
    for ai,i in enumerate(available):
        for j in available[ai+1:]:
            if graph[i,j]:
                continue
            common=blocks[int(i)] & blocks[int(j)]
            removed=blocks[int(i)] | blocks[int(j)]
            gain=float(u[i]+u[j])-sums(removed)
            pairs.append(gain)
            if u[i]>1e-12 and u[j]>1e-12:
                positive_pairs.append(gain)
                if common:
                    shared_pairs.append(gain)
                    shared_details.append(dict(ids=[int(ids[i]),int(ids[j])],gain=gain,added_U=float(u[i]+u[j]),removed_U=sums(removed),shared_U=sums(common),removed=[int(ids[r]) for r in sorted(removed)],add_areas=(n[[i,j]]/32768.0).tolist(),remove_areas=(n[list(sorted(removed))]/32768.0).tolist(),add_rho=rho[[i,j]].tolist(),remove_rho=rho[list(sorted(removed))].tolist(),add_density=(reward[[i,j]]-delta[[i,j]]-b[[i,j]]).tolist(),remove_density=(reward[list(sorted(removed))]-delta[list(sorted(removed))]-b[list(sorted(removed))]).tolist()))
    seen=set(); components=[]
    for i in range(k):
        if i in seen:
            continue
        stack=[i]; seen.add(i); component=[]
        while stack:
            v=stack.pop(); component.append(v)
            for nxt in np.flatnonzero(graph[v]):
                nxt=int(nxt)
                if nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
        sub=graph[np.ix_(component,component)]
        components.append((len(component),bool(int(sub.sum())==len(component)*(len(component)-1))))
    positive=np.flatnonzero(u>1e-12)
    positive_shared=len(shared_pairs)
    top=sorted(shared_details,key=lambda row:row['gain'],reverse=True)[:1]
    quant=lambda x:np.quantile(x,[0,.5,1]).tolist() if len(x) else []
    corr=lambda x,y:float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None
    row=dict(scene=scene,K=k,edges=int(graph.sum()//2),components=components,positive_U=len(positive),chosen=len(chosen),positive_isolated=int(((graph.sum(1)==0)&(u>1e-12)).sum()),single_moves=len(singles),single_gain_max=max(singles) if singles else None,pair_moves=len(pairs),pair_gain_max=max(pairs) if pairs else None,positive_compatible_pairs=len(positive_pairs),positive_shared_blocker_pairs=positive_shared,shared_pair_gain_max=max(shared_pairs) if shared_pairs else None,near_tie_pair_abs_le_eps=sum(abs(v)<=1e-12 for v in pairs),best_shared_pair=top,U_conf_rank_corr=corr(u,rho),U_area_corr=corr(u,n),U_density_corr=corr(u,reward-delta-b),rho_selected=quant(rho[chosen]),rho_rejected_positive=quant(rho[[i for i in available if u[i]>1e-12]]),area_selected=quant(n[chosen]),area_rejected_positive=quant(n[[i for i in available if u[i]>1e-12]]),reward_range=quant(reward),delta_range=quant(delta),g_range=quant(g),b_range=quant(b),selected_positive_pair_none=positive_shared==0)
    print(json.dumps(row,ensure_ascii=False),flush=True)
print(json.dumps(dict(elapsed_seconds=time.monotonic()-started,read_only=True,loaded_GT=False,recomputed_predictions=False)))
