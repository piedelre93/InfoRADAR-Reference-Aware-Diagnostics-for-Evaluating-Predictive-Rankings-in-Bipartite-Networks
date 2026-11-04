"""Explicit literature-comparator equations, independently implemented.

CoLiPE: computeBias.m functional (Yilmaz et al., PNAS 2025), global ranked
edge overlap versus preferential attachment. This is a compatible Python
implementation, NOT distribution or direct execution of the GPL MATLAB code.

XSwap: Zietz et al., GigaScience 2024, analytical degree edge prior and an
independent degree-grouped bipartite swap sampler. NOT original C++ backend.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from .metrics import safe_auc, sampled_pair_data


def colipe_matlab_bias_from_orders(model_order, pa_order):
    """Original CoLiPE computeBias functional, given descending ranked edge indices.

    Replicates MATLAB round(logspace(1,log10(n),100)) behavior for n>=10;
    log10(0) overlap is replaced by 0 as in the author's formula.
    """
    model_order = np.asarray(model_order, dtype=np.int64)
    pa_order = np.asarray(pa_order, dtype=np.int64)
    n = len(model_order)
    if n < 10 or len(pa_order) != n:
        raise ValueError('CoLiPE bias requires >=10 equally sized ranked candidate lists')
    if np.unique(model_order).size != n or np.unique(pa_order).size != n or (np.min(model_order) < 0 or np.min(pa_order) < 0 or np.max(model_order) >= n or np.max(pa_order) >= n):
        raise ValueError('CoLiPE bias input orders must be permutations of the same candidate IDs')
    cutoffs = np.rint(np.logspace(1, np.log10(n), 100)).astype(np.int64)
    inv1 = np.empty(n, dtype=np.int64)
    inv2 = np.empty(n, dtype=np.int64)
    inv1[model_order] = np.arange(n)
    inv2[pa_order] = np.arange(n)
    overlap = np.array([np.count_nonzero((inv1 < k) & (inv2 < k)) for k in cutoffs], dtype=float)
    expected = (cutoffs.astype(float) ** 2) / n
    x = np.log10(cutoffs.astype(float))
    gap = np.diff(x)
    upper = np.dot(np.maximum(0., .5 * (x[:-1] + x[1:])), gap)
    log_expected = np.log10(expected)
    lower = np.dot(np.maximum(0., .5 * (log_expected[:-1] + log_expected[1:])), gap)
    log_actual = np.zeros_like(overlap)
    mask = overlap > 0
    log_actual[mask] = np.log10(overlap[mask])
    actual = np.dot(.5 * (log_actual[:-1] + log_actual[1:]), gap)
    return float((actual - lower) / (upper - lower))


def colipe_matlab_bias(model_scores, pa_scores, seed=7, tie_repeats=16):
    """CoLiPE original bias formula with random ranking tie breaks (not MATLAB runtime)."""
    score = np.asarray(model_scores, dtype=float).ravel()
    pa = np.asarray(pa_scores, dtype=float).ravel()
    if len(score) != len(pa) or len(score) < 10 or not np.all(np.isfinite(score)) or not np.all(np.isfinite(pa)):
        raise ValueError('CoLiPE requires >=10 finite paired scores')
    if int(tie_repeats) < 1:
        raise ValueError('tie_repeats must be >=1')
    rng = np.random.default_rng(seed)
    model_order = np.lexsort((rng.random(len(score)), -score))
    biases = []
    for _ in range(int(tie_repeats)):
        pa_order = np.lexsort((rng.random(len(pa)), -pa))
        biases.append(colipe_matlab_bias_from_orders(model_order, pa_order))
    a = np.asarray(biases)
    return {'status':'OK','method':'CoLiPE computeBias.m-compatible equation (Python independent implementation)',
            'n_candidates':int(len(score)), 'bias':float(a.mean()),
            'tie_min':float(a.min()), 'tie_max':float(a.max()),
            'tie_sd':float(a.std(ddof=1)) if len(a)>1 else None,
            'tie_repeats':int(tie_repeats),'seed':int(seed)}


def colipe_dataset(ds, universe='all-eligible', seed=7, tie_repeats=16):
    if universe == 'all-eligible':
        q,d = np.nonzero(ds.allowed)
    elif universe == 'sampled-test':
        data = sampled_pair_data(ds)
        if data is None:
            return {'status':'NOT_ESTIMABLE','reason':'Background pairs required for sampled-test CoLiPE'}
        q,d = data[0],data[1]
    else:
        raise ValueError('Unknown CoLiPE candidate universe')
    if len(q)<10:
        return {'status':'NOT_ESTIMABLE','reason':'CoLiPE log-overlap integral requires at least 10 candidates',
                'universe':universe,'n_candidates':int(len(q))}
    out=colipe_matlab_bias(ds.scores[q,d], ds.q_degree[q]*ds.d_degree[d],seed=seed,tie_repeats=tie_repeats)
    out['universe']=universe
    out['ranking_unit']='global query-candidate pairs; not within-query top-K'
    out['pa_reference']='product of train-positive query degree and candidate degree'
    return out


def zietz_analytical_edge_prior(q_degree, d_degree, n_train_edges):
    """Analytical XSwap paper prior, u*v/sqrt((u*v)^2+(m-u-v+1)^2)."""
    u = np.asarray(q_degree, dtype=float)
    v = np.asarray(d_degree, dtype=float)
    m = float(n_train_edges)
    uv = u*v
    denom = np.hypot(uv, m-u-v+1)
    return np.divide(uv, denom, out=np.zeros_like(uv,dtype=float), where=denom>0)


@njit(cache=True)
def _swap_chain_numba(u, v, nq, nd, attempts, seed):
    np.random.seed(seed)
    us=u.copy()
    vs=v.copy()
    adj=np.zeros((nq,nd),dtype=np.uint8)
    for k in range(us.size):
        adj[us[k],vs[k]]=1
    accepted=0
    m=us.size
    for _ in range(attempts):
        a=np.random.randint(0,m)
        b=np.random.randint(0,m-1)
        if b>=a:
            b+=1
        qa=us[a];qb=us[b]
        da=vs[a];db=vs[b]
        if qa==qb or da==db or adj[qa,db] or adj[qb,da]:
            continue
        adj[qa,da]=0
        adj[qb,db]=0
        adj[qa,db]=1
        adj[qb,da]=1
        vs[a]=db
        vs[b]=da
        accepted+=1
    return us,vs,adj,accepted


def grouped_xswap_independent(ds, permutations=100, attempts_per_edge=20, seed=7,
                              archive_seed_mode=False, fold_number=1):
    """Independent degree-grouped XSwap-style prior on train-only graph.

    If archive_seed_mode=True, seed for each independent chain reproduces the
    RNG schedule in XSWAP_STRICT_HMDDV2; this does NOT run upstream C++ code.
    """
    if int(permutations)<1 or int(attempts_per_edge)<1:
        raise ValueError('permutations and attempts_per_edge must be positive')
    q,d=np.nonzero(ds.train)
    nq,nd=ds.train.shape
    n=len(q)
    if n<2:
        return {'status':'NOT_ESTIMABLE','reason':'At least two train edges required'},None
    u=q.astype(np.int32)
    v=d.astype(np.int32)
    qdegree=ds.train.sum(axis=1).astype(np.int64)
    ddegree=ds.train.sum(axis=0).astype(np.int64)
    uq, qi=np.unique(qdegree,return_inverse=True)
    ud, di=np.unique(ddegree,return_inverse=True)
    nr=len(uq)
    nc=len(ud)
    group_size=np.bincount(qi,minlength=nr)[:,None]*np.bincount(di,minlength=nc)[None,:]
    counts=np.zeros((nr,nc),dtype=np.int64)
    accepted=0
    for k in range(int(permutations)):
        s=(int(seed)+100003*int(fold_number)+7919*k if archive_seed_mode
           else int(seed)+7919*k)
        steps=int(attempts_per_edge)*n
        # A two-edge perfect matching is a period-two swap chain. Alternate
        # odd/even attempt counts in the normal mode. Keep the historical
        # fixed-length schedule for exact replay of archived XSwap results.
        if n==2 and not archive_seed_mode:
            steps+=k%2
        us,vs,adj,ac=_swap_chain_numba(u,v,nq,nd,steps,s)
        if k==0 or k==permutations-1:
            if (not np.array_equal(adj.sum(axis=1),qdegree) or
                not np.array_equal(adj.sum(axis=0),ddegree) or int(adj.sum())!=n):
                raise RuntimeError('Bipartite degree preservation failed')
        counts+=np.bincount(qi[us]*nc+di[vs],minlength=nr*nc).reshape(nr,nc)
        accepted+=int(ac)
    group_prior=counts/(group_size*int(permutations))
    rate=group_prior[qi[:,None],di[None,:]]
    analytic=zietz_analytical_edge_prior(qdegree[:,None],ddegree[None,:],n)
    out={'status':'OK' if accepted else 'LOW_MOBILITY',
        'method':'independent bipartite degree-grouped XSwap-style, not official xswap C++',
        'permutations':int(permutations),'attempts_per_edge':int(attempts_per_edge),
        'accepted_swaps':int(accepted),'acceptance_rate':float(accepted/(int(permutations)*int(attempts_per_edge)*n+(int(permutations)//2 if n==2 and not archive_seed_mode else 0))),
        'degree_grouped':True,
        'analytical_prior':'Zietz et al. u*v/sqrt((u*v)^2+(m-u-v+1)^2)'}
    data=sampled_pair_data(ds)
    if data is not None and len(data[2])>0:
        a,b,y,s=data
        out['grouped_prior_auc']=safe_auc(y,rate[a,b])
        out['analytic_prior_auc']=safe_auc(y,analytic[a,b])
        out['model_auc']=safe_auc(y,s)
        out['model_minus_grouped_auc']=(out['model_auc']-out['grouped_prior_auc'] if out['model_auc'] is not None and out['grouped_prior_auc'] is not None else None)
        out['mean_abs_grouped_minus_analytic']=float(np.mean(np.abs(rate[a,b]-analytic[a,b])))
    return out,rate
