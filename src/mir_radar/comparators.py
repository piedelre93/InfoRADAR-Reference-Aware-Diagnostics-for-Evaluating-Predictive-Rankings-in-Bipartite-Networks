"""Published-control-inspired comparators; never confuse these with upstream packages.

Our in-house edge swap follows the same 2x2 degree-preserving idea as XSwap,
not the original C++ implementation or its claim to mixing adequacy.
"""
import numpy as np
from .metrics import safe_auc, sampled_pair_data


def edge_swap_prior(ds, permutations=100, attempts_per_edge=20, seed=7):
    """Monte Carlo prior on candidate cells from bipartite train-graph 2x2 swaps.

    Whole training adjacency is permuted. No test labels enter construction. For
    sparse/large graphs prefer the upstream xswap package for production throughput.
    """
    original = ds.train
    row, col = np.nonzero(original)
    n_edges = len(row)
    if n_edges < 2:
        return {'status':'NOT_ESTIMABLE','reason':'At least 2 train edges needed'}, None
    rng = np.random.default_rng(seed)
    rate = np.zeros(original.shape, dtype=np.float64)
    overall_attempts, accepted, fractions = 0, 0, []
    for rep in range(int(permutations)):
        adj = original.copy()
        rr, cc = row.copy(), col.copy()
        this_accepted=0
        for _ in range(int(attempts_per_edge)*n_edges + (rep % 2 if n_edges==2 else 0)):
            i,j = rng.choice(n_edges, size=2, replace=False)
            a,b = rr[i],cc[i]
            c,d = rr[j],cc[j]
            overall_attempts+=1
            if a==c or b==d or adj[a,d] or adj[c,b]:
                continue
            adj[a,b]=False; adj[c,d]=False
            adj[a,d]=True; adj[c,b]=True
            cc[i],cc[j]=d,b
            this_accepted+=1
        accepted+=this_accepted
        fractions.append(this_accepted/max(1,int(attempts_per_edge)*n_edges))
        if not np.array_equal(adj.sum(axis=0), original.sum(axis=0)) or not np.array_equal(adj.sum(axis=1),original.sum(axis=1)):
            raise RuntimeError('Edge-swap degree invariants violated')
        rate+=adj
    rate/=permutations
    result={'status':'OK' if accepted else 'LOW_MOBILITY','algorithm':'in-house bipartite 2x2 edge swap (XSwap-style, not original XSwap)',
            'permutations':int(permutations),'attempts_per_edge':int(attempts_per_edge),
            'attempts_total':int(overall_attempts),'accepted_total':int(accepted),
            'acceptance_rate':float(accepted/max(1,overall_attempts)),
            'fraction_model_test_pairs_with_nonzero_prior':None}
    sampled=sampled_pair_data(ds)
    if sampled is not None:
        qi, di, labels, scores = sampled
        baseline=rate[qi,di]
        result['fraction_model_test_pairs_with_nonzero_prior']=float(np.mean(baseline>0))
        result['sampled_pooled_auroc_prior']=safe_auc(labels,baseline) if accepted else None
        model= safe_auc(labels,scores)
        prior= result['sampled_pooled_auroc_prior']
        result['model_minus_swap_prior_auroc']=None if (model is None or prior is None) else model-prior
    return result, rate


def colipe_inspired(ds, ks=(10,50), degree_cutoff=8):
    """Diagnostic views of CoLiPE/AWARE; *not* upstream MATLAB CoLiPE."""
    from .metrics import pa_overlap, discriminations, safe_ap
    qi, di = np.nonzero(ds.test)
    test_qdeg=ds.q_degree[qi]; test_ddeg=ds.d_degree[di]
    pair_data=sampled_pair_data(ds)
    out={'status':'OK','method':'adapted CoLiPE/AWARE-inspired views, not original framework',
         'views':{
             'algorithm_bias':pa_overlap(ds,ks),
             'benchmark_bias':{'test_positive_disease_degree_quantiles':np.quantile(test_ddeg,[0,.25,.5,.75,1]).tolist() if len(test_ddeg) else None,
                               'test_positives_to_disease_degree_le_cutoff':float(np.mean(test_ddeg<=degree_cutoff)) if len(test_ddeg) else None,
                               'positive_pairs_total':int(len(di))},
             'node_balanced':{},
             'strata':{}
        }}
    if pair_data is None:
        out['views']['node_balanced']={'status':'NOT_ESTIMABLE','reason':'Supply sampled background'}
        out['views']['strata']={'status':'NOT_ESTIMABLE','reason':'Supply sampled background'}
        return out
    qi, di, y, sc=pair_data
    d=ds.d_degree[di]
    within=discriminations(ds)[0]
    out['views']['node_balanced']={
        'query_macro_auroc':within['within_query_auroc_macro'],
        'inverse_training_degree_weighted_pooled_auroc_adaptation':within['inverse_degree_weighted_pooled_auroc_proxy'],
    }
    for label,mask in ((f'disease_degree_le_{degree_cutoff}', d<=degree_cutoff),
                       (f'disease_degree_gt_{degree_cutoff}', d>degree_cutoff)):
        out['views']['strata'][label]={'n_labeled':int(mask.sum()),'n_pos':int(y[mask].sum()),
             'sampled_auc':safe_auc(y[mask],sc[mask]),
             'sampled_average_precision':safe_ap(y[mask],sc[mask])}
    out['views']['summary']={
        'included_views':['algorithm_bias','benchmark_bias','node_balanced','strata'],
        'note':'Narrative aggregation only: no validated CoLiPE composite score is implied.'}
    return out
