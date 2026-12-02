"""Classical retrieval, sampled-pair discrimination and degree-aware controls."""
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score


def tie_hits(scores, labels, k):
    """Expected positive count among top k when score ties break uniformly."""
    n = len(scores)
    k = min(int(k), n)
    if n == 0 or k <= 0:
        return 0.0
    threshold = np.partition(scores, n - k)[n - k]
    above = scores > threshold
    tie = scores == threshold
    return float(np.sum(labels & above) + (k - np.sum(above)) * np.sum(labels & tie) / np.sum(tie))


def tie_ndcg(scores, labels, k):
    """Binary NDCG with uniform random tie-breaking expectation."""
    n = len(scores)
    k = min(int(k), n)
    npos = int(np.sum(labels))
    if npos == 0 or k == 0:
        return np.nan
    ideal = float(np.sum(1.0 / np.log2(np.arange(2, 2 + min(npos, k)))))
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    positive = np.asarray(labels, dtype=int)[order]
    subtotal = 0.0
    j = 0
    while j < k:
        end = j + 1
        while end < n and ordered[end] == ordered[j]:
            end += 1
        r = np.arange(j + 2, min(end, k) + 2)
        subtotal += positive[j:end].sum() / (end - j) * float(np.sum(1.0 / np.log2(r)))
        j = end
    return float(subtotal / ideal)


def retrieval(ds, ks):
    res = []
    for i, q in enumerate(ds.query_ids):
        allowed = ds.allowed[i]
        lab = ds.test[i, allowed]
        if lab.sum() == 0:
            continue
        scores = ds.scores[i, allowed]
        npos = int(lab.sum())
        # Expected reciprocal rank under uniform tie breaking, rather than an
        # arbitrary dependence on the CSV order of tied candidates.
        order = np.argsort(-scores, kind='stable')
        sorted_scores = scores[order]
        sorted_labels = lab[order]
        prefix = 0
        mrr = 0.0
        while prefix < len(scores):
            end = prefix + 1
            while end < len(scores) and sorted_scores[end] == sorted_scores[prefix]:
                end += 1
            positive = int(sorted_labels[prefix:end].sum())
            if positive:
                n = end-prefix
                probability_no_positive = 1.0
                for offset in range(n-positive+1):
                    probability_first = probability_no_positive * positive / (n-offset)
                    mrr += probability_first / (prefix+offset+1)
                    if n-offset-1 > 0:
                        probability_no_positive *= (n-offset-positive)/(n-offset)
                break
            prefix=end
        row = dict(query_id=str(q), n_candidates=int(allowed.sum()), n_heldout=npos,
                   reciprocal_rank=float(mrr),
                   average_precision=float(average_precision_score(lab.astype(int), scores)))
        for k in ks:
            hits = tie_hits(scores, lab, k)
            row[f'hits@{k}'] = hits
            row[f'recall@{k}'] = hits / npos
            row[f'precision@{k}'] = hits / min(k, len(scores))
            row[f'ndcg@{k}'] = tie_ndcg(scores, lab, k)
        res.append(row)
    if not res:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'No queries have held-out positives'}, []
    keys = [x for x in res[0] if x not in ('query_id', 'n_candidates', 'n_heldout')]
    return ({'status': 'OK', 'eligible_queries': len(res), 'heldout_positives': int(sum(r['n_heldout'] for r in res)),
             'metrics': {key: float(np.nanmean([r[key] for r in res])) for key in keys}}, res)


def safe_auc(y, s, weights=None):
    y = np.asarray(y, dtype=int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    if weights is None:
        # Mann-Whitney numerator with exact half-credit ties. Avoid sorting
        # all scores and sklearn validation for every matched QAR comparison.
        s = np.asarray(s)
        neg = np.sort(s[y == 0]); pos = s[y == 1]
        credit2 = np.searchsorted(neg, pos, side='left').sum(dtype=np.int64) + np.searchsorted(neg, pos, side='right').sum(dtype=np.int64)
        return float(credit2 / (2 * len(pos) * len(neg)))
    return float(roc_auc_score(y, s, sample_weight=weights))


def safe_ap(y, s):
    y = np.asarray(y, dtype=int)
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else None


def sampled_pair_data(ds):
    if ds.background is None:
        return None
    q1, d1 = np.nonzero(ds.test)
    q0, d0 = np.nonzero(ds.background)
    qi = np.r_[q1, q0]
    di = np.r_[d1, d0]
    y = np.r_[np.ones(len(q1), dtype=int), np.zeros(len(q0), dtype=int)]
    return qi, di, y, ds.scores[qi, di]


def discriminations(ds):
    data = sampled_pair_data(ds)
    if data is None:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'Provide sampled background pairs for AUROC and AUPRC'}, []
    qi, di, y, s = data
    qdeg = ds.q_degree
    ddeg = ds.d_degree
    per = []
    for i in np.unique(qi):
        mask = qi == i
        if len(np.unique(y[mask])) != 2:
            continue
        per.append({'query_id': str(ds.query_ids[i]), 'n_labeled': int(mask.sum()),
                    'auroc': safe_auc(y[mask], s[mask]), 'auprc': safe_ap(y[mask], s[mask])})
    if per:
        macro = float(np.mean([r['auroc'] for r in per]))
        macro_ap = float(np.mean([r['auprc'] for r in per]))
    else:
        macro = macro_ap = None
    weights = 0.5 / (1 + qdeg[qi]) + 0.5 / (1 + ddeg[di])
    out = {'status': 'OK', 'labeled_pairs': len(y), 'positives': int(y.sum()),
           'background_pairs': int(len(y)-y.sum()), 'sampled_pooled_auroc': safe_auc(y, s),
           'sampled_pooled_auprc': safe_ap(y, s), 'within_query_auroc_macro': macro,
           'within_query_auprc_macro': macro_ap, 'eligible_within_query_auroc': len(per),
           'entity_balanced_auc_macro': macro,
           'inverse_degree_weighted_pooled_auroc_proxy': safe_auc(y, s, weights=weights / weights.mean()),
           'degree_prior_sampled_pooled_auroc': safe_auc(y, np.log1p(ddeg[di])),
           'degree_product_sampled_pooled_auroc': safe_auc(y, np.log1p(qdeg[qi])+np.log1p(ddeg[di])),
           'note': 'Background pairs are unannotated, not validated biological negatives. '
                   'Inverse-degree weighting is an AWARE-inspired proxy, not the published optimization.'}
    return out, per


def exact_degree_auroc(ds, mode='exact'):
    data = sampled_pair_data(ds)
    if data is None:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'Labeled sampled background required'}
    qi, di, y, s = data
    deg = ds.d_degree[di]
    if mode == 'log2':
        deg = np.floor(np.log2(1+deg)).astype(int)
    cnt = 0
    favorable = 0.
    eligible = set()
    for q in np.unique(qi):
        ii = qi == q
        for degree in np.unique(deg[ii]):
            jj = ii & (deg == degree)
            yy = y[jj]
            npos, nneg = int(yy.sum()), int((1-yy).sum())
            if npos == 0 or nneg == 0:
                continue
            eligible.add(int(q))
            favorable += float(roc_auc_score(yy, s[jj])) * npos*nneg
            cnt += npos*nneg
    return {'status': 'OK' if cnt else 'NOT_ESTIMABLE', 'mode': mode,
            'auroc': float(favorable/cnt) if cnt else None,
            'eligible_queries': len(eligible), 'positive_negative_comparisons': int(cnt),
            'note': 'Comparison-weighted within-query, degree-matched sampled-pair AUROC.'}


def pa_overlap(ds, ks):
    """A top-K overlap with training preferential-attachment ranking, NOT CoLiPE."""
    degree = ds.d_degree
    result = {}
    for k in ks:
        fractions = []
        for i in range(len(ds.query_ids)):
            eligible = np.flatnonzero(ds.allowed[i])
            if len(eligible)==0 or ds.test[i].sum() == 0:
                continue
            keff = min(k, len(eligible))
            model_ord = np.lexsort((eligible, -ds.scores[i,eligible]))[:keff]
            prior_ord = np.lexsort((eligible, -degree[eligible]))[:keff]
            n = len(set(eligible[model_ord]) & set(eligible[prior_ord]))
            fractions.append(n / keff)
        result[f'pa_top{k}_overlap_fraction'] = float(np.mean(fractions)) if fractions else None
    return {'status': 'OK', 'overlap': result,
            'note': 'Adapted within-query top-K preferential attachment overlap, not the complete CoLiPE bias score.'}


def spearman_rows(ds, max_pairs=500, seed=7):
    rng = np.random.default_rng(seed)
    n = len(ds.query_ids)
    groups = {}
    for i, deg in enumerate(ds.q_degree):
        groups.setdefault(int(deg), []).append(i)
    pairs=[]
    for grp in groups.values():
        if len(grp) > 1:
            for i in grp:
                for j in grp:
                    if j > i:
                        pairs.append((i,j))
    if not pairs:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'No training-degree matched query pairs'}
    inds = rng.choice(len(pairs), size=min(max_pairs,len(pairs)), replace=False)
    corr=[]
    for index in inds:
        i,j = pairs[int(index)]
        mask = ds.allowed[i] & ds.allowed[j]
        if mask.sum() < 3:
            continue
        v = spearmanr(ds.scores[i, mask], ds.scores[j, mask]).statistic
        if np.isfinite(v):
            corr.append(float(v))
    return {'status': 'OK' if corr else 'NOT_ESTIMABLE', 'mean_spearman': float(np.mean(corr)) if corr else None,
            'pairs_evaluated': len(corr), 'seed': seed,
            'note': 'Within exact training-query-degree groups, symmetric eligible candidate masks.'}
