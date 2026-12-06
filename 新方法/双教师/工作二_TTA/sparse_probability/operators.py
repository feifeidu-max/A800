"""Fixed sparse spatial probability correction; NumPy/SciPy, no learned model."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

VOXEL, RADIUS, K, QUERY_BLOCK, CLASSES = .05, .3, 6, 128, 57


def require(ok, message):
    if not bool(ok): raise ValueError(message)


def probabilities(value, name):
    q=np.asarray(value)
    require(q.ndim==2 and q.shape[1]==CLASSES and len(q) and q.dtype.kind=='f', name+' must be floating [N,57]')
    require(np.isfinite(q).all() and (q>=0).all() and (np.abs(q.sum(1,dtype=np.float64)-1)<=1e-5).all(), name+' invalid probabilities')
    return q


def pool_geometry(coord,feat):
    xyz=np.asarray(coord,dtype=np.float64); features=np.asarray(feat,dtype=np.float64)
    require(xyz.ndim==2 and xyz.shape[1]==3 and len(xyz) and features.shape==(len(xyz),256), 'geometry/feature shape')
    require(np.isfinite(xyz).all() and np.isfinite(features).all(), 'nonfinite geometry/feature')
    scaled=np.floor(xyz/VOXEL); limit=np.iinfo(np.int64)
    require((scaled>=limit.min).all() and (scaled<2**63).all(), 'voxel coordinates exceed int64')
    key,inverse,count=np.unique(scaled.astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    node_coord=np.zeros((len(key),3),np.float64); node_feat=np.zeros((len(key),256),np.float64)
    np.add.at(node_coord,inverse,xyz); np.add.at(node_feat,inverse,features)
    node_coord/=count[:,None]; node_feat/=count[:,None]
    norm=np.linalg.norm(node_feat,axis=1)
    require(np.isfinite(norm).all() and (norm>0).all(), 'zero or nonfinite pooled feature norm')
    node_feat/=norm[:,None]
    return dict(voxel_key=key.astype(np.int64),inverse=inverse.astype(np.int64),node_coord=node_coord,
                node_feat=node_feat,node_count=count.astype(np.int64))


def build_graph(pooled):
    xyz=np.asarray(pooled['node_coord']); feat=np.asarray(pooled['node_feat']); m=len(xyz)
    require(xyz.shape==(m,3) and feat.shape==(m,256) and m>0 and xyz.dtype==feat.dtype==np.float64, 'pooled geometry schema')
    require(np.isfinite(xyz).all() and np.isfinite(feat).all() and np.allclose(np.linalg.norm(feat,axis=1),1,rtol=0,atol=1e-12), 'invalid pooled features')
    tree=cKDTree(xyz); edges=[]
    for start in range(0,m,QUERY_BLOCK):
        stop=min(start+QUERY_BLOCK,m)
        lists=tree.query_ball_point(xyz[start:stop],r=RADIUS,eps=0.)
        for offset,candidates in enumerate(lists):
            i=start+offset; ids=np.asarray(candidates,dtype=np.int64); ids=ids[ids!=i]
            if not len(ids): continue
            delta=xyz[ids]-xyz[i]; d2=np.einsum('ij,ij->i',delta,delta)
            eligible=d2<=RADIUS*RADIUS; ids,d2=ids[eligible],d2[eligible]
            selected=ids[np.lexsort((ids,d2))[:K]]
            if len(selected): edges.append(np.column_stack((np.full(len(selected),i,np.int64),selected)))
    if edges:
        directed=np.concatenate(edges); unique=np.unique(np.sort(directed,axis=1),axis=0)
        delta=feat[unique[:,0]]-feat[unique[:,1]]; dist2=np.einsum('ij,ij->i',delta,delta)
        positive=dist2[dist2>0]; sigma2=float(np.median(positive)) if len(positive) else 1.
        require(np.isfinite(sigma2) and sigma2>0, 'invalid feature bandwidth')
        strength=np.exp(-dist2/(2*sigma2)); require(np.isfinite(strength).all() and (strength>=0).all(), 'nonfinite/negative edge weights')
        underflow_count=int(np.count_nonzero(strength==0))
        ij=np.concatenate((unique,unique[:,::-1])); data=np.tile(strength,2)
        matrix=csr_matrix((data,(ij[:,0],ij[:,1])),shape=(m,m),dtype=np.float64); matrix.eliminate_zeros(); matrix.sort_indices()
        row_sum=np.asarray(matrix.sum(axis=1)).reshape(-1); isolated=row_sum==0
        matrix.data/=np.repeat(np.where(isolated,1.,row_sum),np.diff(matrix.indptr))
    else:
        unique=np.empty((0,2),np.int64); sigma2=1.; underflow_count=0; matrix=csr_matrix((m,m),dtype=np.float64); isolated=np.ones(m,bool)
    degree=np.diff(matrix.indptr).astype(np.int64); normalized=np.asarray(matrix.sum(axis=1)).reshape(-1)
    row_error=float(np.max(np.abs(normalized[~isolated]-1))) if (~isolated).any() else 0.
    require(row_error<=1e-12 and (normalized[isolated]==0).all(), 'invalid CSR normalization')
    graph=dict(pooled); graph.update(csr_indptr=matrix.indptr.astype(np.int64),csr_indices=matrix.indices.astype(np.int64),
          csr_weight=matrix.data.astype(np.float64),unique_edge=unique.astype(np.int64),sigma2=np.asarray(sigma2),
          isolated_mask=isolated,isolated_count=np.asarray(isolated.sum(),np.int64),degree=degree,
          undirected_edge_count=np.asarray(len(unique),np.int64),underflow_edge_count=np.asarray(underflow_count,np.int64),
          row_sum_max_error=np.asarray(row_error))
    return graph


def _node_inverse(inverse,node_count,n):
    inverse=np.asarray(inverse); count=np.asarray(node_count)
    require(inverse.dtype==np.int64 and inverse.shape==(n,) and count.dtype==np.int64 and count.ndim==1 and len(count), 'node inverse/count schema')
    require((count>0).all() and (inverse>=0).all() and (inverse<len(count)).all(), 'node inverse/count range')
    require(np.array_equal(np.bincount(inverse,minlength=len(count)),count), 'node counts do not match inverse')
    return inverse,count


def pool_probability(q,inverse,node_count):
    q=probabilities(q,'q'); inverse,count=_node_inverse(inverse,node_count,len(q))
    result=np.zeros((len(count),CLASSES),np.float64); np.add.at(result,inverse,q.astype(np.float64)); result/=count[:,None]
    require(np.isfinite(result).all(), 'nonfinite pooled probability')
    return result


def _matrix(graph):
    indptr=np.asarray(graph['csr_indptr']); indices=np.asarray(graph['csr_indices']); weights=np.asarray(graph['csr_weight'])
    require(indptr.dtype==np.int64 and indices.dtype==np.int64 and weights.dtype==np.float64 and indptr.ndim==indices.ndim==weights.ndim==1, 'invalid CSR dtype')
    m=len(indptr)-1
    require(m>0 and indptr[0]==0 and indptr[-1]==len(indices)==len(weights) and (np.diff(indptr)>=0).all(), 'invalid CSR pointers')
    require((indices>=0).all() and (indices<m).all() and np.isfinite(weights).all() and (weights>0).all(), 'invalid CSR entries')
    matrix=csr_matrix((weights.copy(),indices.copy(),indptr.copy()),shape=(m,m))
    require(matrix.has_canonical_format and not np.any(matrix.diagonal()), 'CSR duplicate/unsorted/self edge')
    transpose=matrix.copy(); transpose.data=np.ones_like(transpose.data)
    require((transpose-transpose.T).nnz==0, 'CSR adjacency must be symmetric')
    row_sum=np.asarray(matrix.sum(1)).reshape(-1); isolated=np.diff(indptr)==0
    require(np.all(np.abs(row_sum[~isolated]-1)<=1e-12) and (row_sum[isolated]==0).all(), 'CSR row sums invalid')
    require(np.array_equal(isolated,np.asarray(graph['isolated_mask'])), 'CSR isolated mask mismatch')
    return matrix,isolated


def _anchored(q,message,lam):
    logq=np.full(q.shape,-np.inf,np.float64); np.log(q,out=logq,where=q>0)
    logits=logq+lam*message; maximum=np.max(logits,axis=1,keepdims=True)
    require(np.isfinite(maximum).all(), 'empty probability support')
    value=np.exp(logits-maximum); value/=value.sum(1,keepdims=True)
    require(np.isfinite(value).all(), 'nonfinite probability update')
    return value


def propagate(q_node,graph,lam,steps):
    q=probabilities(q_node,'q_node'); require(q.dtype==np.float64,'q_node must be float64')
    require(np.isfinite(lam) and lam>=0 and isinstance(steps,(int,np.integer)) and not isinstance(steps,(bool,np.bool_)) and steps>=1, 'invalid lambda/steps')
    matrix,isolated=_matrix(graph); require(matrix.shape[0]==len(q), 'graph/probability node count mismatch')
    if lam==0 or matrix.nnz==0:
        return dict(node_prob=q.copy(),message=np.zeros_like(q),trace=[dict(step=0,max_change=0.,max_row_error=0.)])
    current=q.copy(); trace=[]
    for step in range(1,int(steps)+1):
        message=np.asarray(matrix@current,dtype=np.float64); updated=_anchored(q,message,float(lam)); updated[isolated]=q[isolated]
        trace.append(dict(step=step,max_change=float(np.max(np.abs(updated-current))),max_row_error=float(np.max(np.abs(updated.sum(1)-1)))))
        current=updated
    return dict(node_prob=current,message=message,trace=trace)


def lift_probability(q_raw,inverse,message,lam,isolated_mask=None):
    q=probabilities(q_raw,'q_raw'); inv=np.asarray(inverse); msg=np.asarray(message)
    require(inv.dtype==np.int64 and inv.shape==(len(q),) and msg.dtype==np.float64 and msg.ndim==2 and msg.shape[1]==CLASSES and len(msg), 'lift schema')
    require((inv>=0).all() and (inv<len(msg)).all() and np.isfinite(msg).all() and np.isfinite(lam) and lam>=0, 'invalid lift inputs')
    isolated=np.zeros(len(msg),bool) if isolated_mask is None else np.asarray(isolated_mask)
    require(isolated.dtype==np.bool_ and isolated.shape==(len(msg),), 'invalid isolated mask')
    require((msg[isolated]==0).all(), 'isolated node must have exactly zero message')
    if lam==0 or np.count_nonzero(msg)==0:
        return q.copy()
    result=_anchored(q.astype(np.float64),msg[inv],float(lam))
    result[isolated[inv]]=q[isolated[inv]]
    return result
