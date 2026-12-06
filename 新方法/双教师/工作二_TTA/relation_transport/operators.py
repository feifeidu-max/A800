#!/usr/bin/env python3
"""Fixed finite-iteration typed soft transport; synthetic/caller tensors only.

Batch-vectorized float64 Torch operations run on the caller's device. No model,
labels, rigid producer, adaptive iterations, or convergence/success claim.
"""
import torch

N, BETA, ALPHA, EPS, OUTER, SINK, MARGINAL_TOL = 33, 1/33, .5, .05, 10, 100, 1e-6


def require(ok, message):
    if not bool(ok): raise ValueError(message)


@torch.no_grad()
def masses(mask):
    require(mask.ndim == 2 and mask.shape[1] == N and mask.dtype == torch.bool and mask.shape[0] > 0, 'mask must be bool[B,33]')
    count = mask.sum(1)
    require(torch.all(mask[:,0]) and torch.all((count >= 6)&(count <= N)), 'center valid; 6..33 valid points required')
    p = mask.to(torch.float64)*(1-BETA)/(count-1)[:,None]; p[:,0] = BETA
    return p


@torch.no_grad()
def prepare_patch(coord, normal, mask):
    """Original 16-bin descriptors: distance[0,.6], |normal dot|[0,1], each L1.

    Padding never contributes. Both histograms exclude the point itself, use 8
    equal-width bins with the rightmost endpoint included in the final bin.
    """
    p = masses(mask)
    require(coord.shape == normal.shape == (*mask.shape,3) and coord.device == normal.device == mask.device, 'patch axes/device')
    require(torch.isfinite(coord[mask]).all() and torch.isfinite(normal[mask]).all(), 'nonfinite valid geometry')
    x = torch.where(mask[:,:,None],coord.to(torch.float64),0.)
    v = torch.where(mask[:,:,None],normal.to(torch.float64),0.)
    scale = v.abs().amax(2,keepdim=True); require(torch.all(scale.squeeze(-1)[mask] > 0), 'valid normal must be nonzero')
    v = v/scale.clamp_min(torch.finfo(torch.float64).tiny); v = v/torch.linalg.vector_norm(v,dim=2,keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
    distance = torch.cdist(x,x); distance.diagonal(dim1=1,dim2=2).zero_(); pair = mask[:,:,None]&mask[:,None,:]
    require(torch.isfinite(distance[pair]).all() and torch.all(distance[pair] <= .6+1e-12), 'patch pair distance outside [0,.6]')
    D = torch.where(pair,(distance/.6).clamp(0.,1.),0.)
    others = pair&~torch.eye(N,dtype=torch.bool,device=mask.device)[None]
    hist = []
    for value in (D,torch.abs(v@v.transpose(1,2)).clamp(0.,1.)):
        bins = (value*8).floor().to(torch.int64).clamp(0,7)
        h = torch.zeros((*mask.shape,8),dtype=torch.float64,device=mask.device)
        h.scatter_add_(2,bins,others.to(torch.float64)); h /= (mask.sum(1)-1)[:,None,None]
        hist.append(h)
    return dict(D=D,hist=torch.cat(hist,dim=2),mass=p,mask=mask)


@torch.no_grad()
def pair_cost(hq, hs, query_mask, support_mask):
    require(hq.shape == hs.shape == (*query_mask.shape,16) and query_mask.shape == support_mask.shape, 'descriptor axes')
    require(hq.dtype == hs.dtype == torch.float64 and hq.device == hs.device == query_mask.device == support_mask.device, 'descriptor dtype/device')
    for h,mask in ((hq,query_mask),(hs,support_mask)):
        require(torch.isfinite(h).all() and torch.all(h >= 0) and torch.allclose(h.reshape(*mask.shape,2,8).sum(-1)[mask],torch.ones((int(mask.sum()),2),dtype=h.dtype,device=h.device),atol=1e-12,rtol=0), 'two L1 histogram blocks required')
    denominator = hq[:,:,None,:]+hs[:,None,:,:]
    terms = (hq[:,:,None,:]-hs[:,None,:,:]).square()/denominator.clamp_min(torch.finfo(torch.float64).tiny)
    M = .25*torch.where(denominator > 0,terms,0.).sum(-1)
    return torch.where(query_mask[:,:,None]&support_mask[:,None,:],M,0.)


@torch.no_grad()
def uniform(p,q):
    T = p[:,:,None]*q[:,None,:]/(1-BETA); T[:,0,:]=0.; T[:,:,0]=0.; T[:,0,0]=BETA
    return T


@torch.no_grad()
def sinkhorn(cost,p,q):
    """Exactly 100 log-domain context updates; fixed center mass is separate."""
    a,b = p[:,1:],q[:,1:]; valid_a,valid_b = a > 0,b > 0
    kernel = torch.where(valid_a[:,:,None]&valid_b[:,None,:],-cost[:,1:,1:]/EPS,-torch.inf)
    loga,logb = a.clamp_min(torch.finfo(a.dtype).tiny).log(),b.clamp_min(torch.finfo(b.dtype).tiny).log()
    u,v = torch.zeros_like(a),torch.zeros_like(b)
    for _ in range(SINK):
        u = torch.where(valid_a,loga-torch.logsumexp(kernel+v[:,None,:],dim=2),0.)
        v = torch.where(valid_b,logb-torch.logsumexp(kernel+u[:,:,None],dim=1),0.)
    T = torch.zeros_like(cost); T[:,1:,1:] = torch.exp(kernel+u[:,:,None]+v[:,None,:]); T[:,0,0]=BETA
    return T


@torch.no_grad()
def relation_gradient(Dq,Ds,T,p,q):
    return (Dq.square()@p[:,:,None])+(Ds.square()@q[:,:,None]).transpose(1,2)-2*(Dq@T@Ds.transpose(1,2))


@torch.no_grad()
def components(M,Dq,Ds,T):
    """Exact four-index squared GW energy, using T's actual row/column sums."""
    cm = (M*T).sum((1,2))
    cg = (relation_gradient(Dq,Ds,T,T.sum(2),T.sum(1))*T).sum((1,2))
    require(torch.all(cg >= -1e-12), 'negative relation energy beyond roundoff')
    cg = cg.clamp_min(0.)
    return dict(C_M=cm,C_G=cg,E=(1-ALPHA)*cm+ALPHA*cg)


@torch.no_grad()
def coupling_gate(T,p,q,query_mask,support_mask):
    rowerr = (T.sum(2)-p).abs().amax(1); colerr = (T.sum(1)-q).abs().amax(1)
    valid = query_mask[:,:,None]&support_mask[:,None,:]
    finite = torch.isfinite(T).all((1,2)); nonnegative = (T >= 0).all((1,2))
    pinned = (T[:,0,0] == BETA)&(T[:,0,1:] == 0).all(1)&(T[:,1:,0] == 0).all(1)
    padding = torch.where(valid,0.,T).abs().amax((1,2)) == 0
    passed = finite&nonnegative&pinned&padding&(rowerr <= MARGINAL_TOL)&(colerr <= MARGINAL_TOL)
    return dict(passed=passed,row_marginal_linf=rowerr,column_marginal_linf=colerr,finite=finite,nonnegative=nonnegative,pinned=pinned,padding_zero=padding)


@torch.no_grad()
def fgw(M,Dq,Ds,p,q):
    T = uniform(p,q); trace = [components(M,Dq,Ds,T)['E']]; direction = None
    for k in range(OUTER):
        gradient = (1-ALPHA)*M+2*ALPHA*relation_gradient(Dq,Ds,T,p,q)
        S = sinkhorn(gradient,p,q); direction = (gradient*(S-T)).sum((1,2)); gamma = 2/(k+2)
        T = (1-gamma)*T+gamma*S; T[:,0,:]=0.; T[:,:,0]=0.; T[:,0,0]=BETA
        trace.append(components(M,Dq,Ds,T)['E'])
    return T,dict(objective_trace=torch.stack(trace,dim=1),last_linear_directional_derivative=direction,outer_iterations=OUTER,sinkhorn_iterations_per_outer=SINK)


@torch.no_grad()
def shuffle_relation(Ds,permutation,mask):
    require(permutation.shape == mask.shape and permutation.dtype == torch.int64 and permutation.device == mask.device, 'permutation axes/dtype/device')
    ids = torch.arange(N,device=mask.device).expand_as(permutation)
    require(torch.equal(permutation.sort(1).values,ids) and torch.all(permutation[:,0] == 0), 'center-preserving full permutation required')
    context = mask.clone(); context[:,0]=False
    require(torch.equal(mask.gather(1,permutation),mask) and torch.all(permutation[context] != ids[context]) and torch.all(permutation[~mask] == ids[~mask]), 'context derangement; padding unchanged')
    return Ds.gather(1,permutation[:,:,None].expand(-1,-1,N)).gather(2,permutation[:,None,:].expand(-1,N,-1))


@torch.no_grad()
def solve_costs(M,Dq,Ds,p,q,query_mask,support_mask,relation_permutation=None):
    """uniform, descriptor OT, radial OT, ten-step FGW; optional shuffled Ds.

    All scores use E=.5*C_M+.5*C_G. OT/radial each run one 100-step solve;
    FGW/shuffle each run ten. A passed hard gate is not a convergence claim.
    """
    require(M.ndim == 3 and M.shape == Dq.shape == Ds.shape == (p.shape[0],N,N) and p.shape == q.shape == query_mask.shape == support_mask.shape, 'batch axes')
    require(all(v.dtype == torch.float64 and v.device == M.device and torch.isfinite(v).all() for v in (M,Dq,Ds,p,q)), 'finite float64 tensors on one device required')
    require(query_mask.device == support_mask.device == M.device and torch.equal(p,masses(query_mask)) and torch.equal(q,masses(support_mask)), 'fixed masked masses required')
    require(torch.all((M >= 0)&(M <= 1+1e-12)) and torch.all((Dq >= 0)&(Dq <= 1)) and torch.all((Ds >= 0)&(Ds <= 1)), 'cost range [0,1]')
    for D in (Dq,Ds): require(torch.allclose(D,D.transpose(1,2),atol=1e-12,rtol=0) and torch.all(D.diagonal(dim1=1,dim2=2) == 0), 'symmetric zero-diagonal relation required')
    radial = (Dq[:,:,0,None]-Ds[:,None,:,0]).square()
    candidates = dict(uniform=(uniform(p,q),dict(outer_iterations=0,sinkhorn_iterations=0)),
                      OT=(sinkhorn((1-ALPHA)*M,p,q),dict(outer_iterations=0,sinkhorn_iterations=SINK)),
                      radial_OT=(sinkhorn((1-ALPHA)*M+2*ALPHA*BETA*radial,p,q),dict(outer_iterations=0,sinkhorn_iterations=SINK)))
    candidates['FGW'] = fgw(M,Dq,Ds,p,q); relations = {name:Ds for name in candidates}
    if relation_permutation is not None:
        shuffled = shuffle_relation(Ds,relation_permutation,support_mask); candidates['relation_shuffle'] = fgw(M,Dq,shuffled,p,q); relations['relation_shuffle']=shuffled
    result = {}
    for name,(T,diagnostics) in candidates.items():
        gate = coupling_gate(T,p,q,query_mask,support_mask); require(gate['passed'].all(), 'coupling hard gate failed: '+name)
        score = components(M,Dq,relations[name],T)
        require(all(torch.isfinite(v).all() for v in score.values()), 'nonfinite branch energy: '+name)
        result[name] = dict(coupling=T,**score,gate=gate,diagnostics=diagnostics)
    return result


@torch.no_grad()
def solve_pair_batch(query_coord,query_normal,support_coord,support_normal,query_mask,support_mask,relation_permutation=None):
    query = prepare_patch(query_coord,query_normal,query_mask); support = prepare_patch(support_coord,support_normal,support_mask)
    M = pair_cost(query['hist'],support['hist'],query_mask,support_mask)
    return solve_costs(M,query['D'],support['D'],query['mass'],support['mass'],query_mask,support_mask,relation_permutation)
