"""Paper-specified PDC and common-candidate exact-degree QAR."""
import numpy as np
from .metrics import tie_hits, safe_auc, sampled_pair_data


def pdc(ds, bootstraps=0, seed=7, degree_scale="raw", center_scope="all"):
    if degree_scale not in ("raw", "log1p") or center_scope not in ("all", "eligible"):
        raise ValueError("Invalid PDC intervention")
    data = sampled_pair_data(ds)
    if data is None:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'Sampled background required for pooled AUROC'}
    qi, di, y, model = data
    qdeg, ddeg = ds.q_degree, ds.d_degree
    if len(np.unique(y)) < 2:
        return {"status": "NOT_ESTIMABLE", "reason": "Pooled AUROC requires both classes"}
    transform = np.log1p if degree_scale == "log1p" else lambda x: x
    prior = transform(ddeg[di].astype(float))
    offset = transform(qdeg[qi].astype(float))
    a, b = safe_auc(y, prior), safe_auc(y, prior+offset)
    from scipy.stats import rankdata
    means = {}; invariant = True
    for i in np.unique(qi):
        mask = ds.allowed[i] if center_scope == 'eligible' else (ds.scored_mask[i] if ds.scored_mask is not None else slice(None))
        row = np.asarray(ds.scores[i,mask],dtype=np.longdouble)
        means[int(i)] = np.mean(row,dtype=np.longdouble)
        shifted = row-means[int(i)]
        invariant &= bool(np.isfinite(shifted).all() and np.array_equal(rankdata(row),rankdata(shifted)))
    centered = model.astype(np.longdouble) - np.array([means[int(i)] for i in qi],dtype=np.longdouble)
    out = {'status': 'OK', 'sampled_pairs': int(len(y)), 'positives': int(y.sum()),
           'background_pairs': int(len(y)-y.sum()),
           'degree_prior_auroc': a, 'degree_plus_query_auroc': b,
           'pdc_degree_reference': float(b-a),
           'model_pooled_auroc': safe_auc(y, model),
           'model_row_centered_auroc': safe_auc(y, centered),
           'pdc_model_row_centering': float(safe_auc(y, centered)-safe_auc(y, model)),
           'degree_scale': degree_scale, 'center_scope': center_scope, 'row_ranks_invariant': invariant,
           'original_decomposition': auc_decomposition(qi, y, model),
           'centered_decomposition': auc_decomposition(qi, y, centered),
           'note': 'Signed transformed-minus-original AUROC on fixed labeled pairs.'}
    if not invariant:
        out.update(model_row_centered_auroc=None,pdc_model_row_centering=None,centered_decomposition=None,
                   row_centering_warning='Floating-point centering changed within-row ranks; centered contrast withheld.')
    if bootstraps:
        rng = np.random.default_rng(seed)
        present = np.unique(qi)
        vals=[]
        for _ in range(bootstraps):
            sample = rng.choice(present, size=len(present), replace=True)
            idx=np.concatenate([np.flatnonzero(qi == q) for q in sample])
            va, vb = safe_auc(y[idx], prior[idx]), safe_auc(y[idx], (prior+offset)[idx])
            if va is not None and vb is not None:
                vals.append(vb-va)
        out['query_bootstrap_95pct'] = [float(v) for v in np.quantile(vals, [.025, .975])] if vals else None
        out['bootstrap_replicates_valid'] = len(vals)
    return out


def donors_for(ds, pool='test-panel', degree_match='exact'):
    qdeg = ds.q_degree
    if pool == 'test-panel':
        panel = ds.test.any(axis=1)
        if ds.background is not None:
            panel |= ds.background.any(axis=1)
    elif pool == 'test-positive':
        panel = ds.test.any(axis=1)
    elif pool == 'all':
        panel = np.ones(len(qdeg), dtype=bool)
    else:
        raise ValueError('Unsupported QAR donor pool')
    candidate = np.flatnonzero(panel)
    recipients = np.flatnonzero(ds.test.any(axis=1))
    donors = {}
    for q in recipients:
        if degree_match == 'exact':
            v = candidate[(qdeg[candidate] == qdeg[q]) & (candidate != q)]
        elif degree_match == 'quartile':
            # Discrete rank quartiles in selected donor panel, including ties.
            rk = np.searchsorted(np.quantile(qdeg[candidate], [.25,.5,.75]), qdeg[q], side='left')
            slots = np.searchsorted(np.quantile(qdeg[candidate], [.25,.5,.75]), qdeg[candidate], side='left')
            v = candidate[(slots == rk) & (candidate != q)]
        else:
            raise ValueError('degree_match must be exact or quartile')
        if len(v):
            donors[int(q)] = v
    return donors


def qar(ds, k=50, pool='test-panel', degree_match='exact', max_donors=0, seed=7):
    if k < 1 or max_donors < 0:
        raise ValueError("QAR requires positive K and nonnegative donor limit")
    donor_map = donors_for(ds, pool, degree_match)
    if not donor_map:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'No recipients have matched donors'}, []
    rng = np.random.default_rng(seed)
    native = donor = retained = 0.0
    per=[]
    for q in sorted(donor_map):
        donors=donor_map[q]
        if max_donors and len(donors) > max_donors:
            donors=np.sort(rng.choice(donors, size=max_donors, replace=False))
        n,d,p=0.,0.,0.
        eligible=0
        for j in donors:
            mask = ds.allowed[q] & ds.allowed[j]
            if not mask.any():
                continue
            eligible += 1
            labels = ds.test[q,mask]
            n += tie_hits(ds.scores[q,mask], labels, k)
            d += tie_hits(ds.scores[j,mask], labels, k)
            p += float(labels.sum())
        if not eligible:
            continue
        n/=eligible
        d/=eligible
        p/=eligible
        native+=n
        donor+=d
        retained+=p
        per.append({'query_id':str(ds.query_ids[q]), 'matched_donors':eligible,
                    'native_hits_common_mask':n, 'donor_hits_common_mask':d,
                    'retained_positives_common_mask':p,
                    'native_minus_donor_hits':n-d})
    out = {'status': 'OK' if donor > 0 else 'NOT_ESTIMABLE', 'k': k,
           'pool': pool, 'degree_match': degree_match, 'recipients':len(per),
           'ordered_donor_pairs':int(sum(r['matched_donors'] for r in per)),
           'potential_matched_pairs':int(sum(len(v) for v in donor_map.values())),
           'original_heldout_positives_eligible':int(sum(ds.test[q].sum() for q in donor_map if any(r['query_id']==str(ds.query_ids[q]) for r in per))),
           'average_retained_heldout_positives':retained,
           'native_hits':native, 'donor_hits':donor,
           'qar_ratio':float(native/donor) if donor else None,
           'native_minus_donor_hits':native-donor,
           'note':'Symmetric common-candidate mask removes training positives of BOTH recipient and donor. '
                  'Aggregation averages over matched donors within each recipient, then sums hits.'}
    if donor == 0: out['reason'] = 'No eligible common-candidate comparisons or zero matched retrieval'
    if pool == 'all':
        out['provenance_warning'] = 'All-query donor pool differs from the original HMDD v3.2 sampled-test-panel pool.'
    return out, per


def qar_auc(ds, pool='test-panel', degree_match='exact', max_donors=0, seed=7):
    if ds.background is None:
        return {'status': 'NOT_ESTIMABLE', 'reason':'Requires sampled background pairs'}
    donors=donors_for(ds,pool,degree_match)
    rng=np.random.default_rng(seed)
    native=[]; donor=[]; count=0
    for q in sorted(donors):
        js=donors[q]
        if max_donors and len(js)>max_donors:
            js=np.sort(rng.choice(js,size=max_donors,replace=False))
        n=[]; d=[]
        for j in js:
            idx=ds.allowed[q] & ds.allowed[j] & (ds.test[q] | ds.background[q])
            y=ds.test[q,idx].astype(int)
            if len(np.unique(y))<2:
                continue
            n.append(safe_auc(y,ds.scores[q,idx]))
            d.append(safe_auc(y,ds.scores[j,idx]))
        if d:
            native.append(float(np.mean(n))); donor.append(float(np.mean(d))); count+=len(d)
    result={'status':'OK' if donor and np.mean(donor)>0 else 'NOT_ESTIMABLE',
            'recipients':len(donor), 'ordered_donor_pairs':count,
            'native_auroc_mean':float(np.mean(native)) if native else None,
            'donor_auroc_mean':float(np.mean(donor)) if donor else None,
            'qar_auc_ratio':float(np.mean(native)/np.mean(donor)) if donor and np.mean(donor)>0 else None,
            'note':'Both rankings use the same common eligible two-class recipient pairs; equal query weight.'}
    if result['status']!='OK': result['reason']='No eligible two-class comparisons or zero donor AUROC'
    if donor: result['qar_auc_difference']=float(np.mean(native)-np.mean(donor))
    return result


def auc_decomposition(qi, y, scores):
    """Exact comparison-weighted decomposition (half credit for ties)."""
    pooled=safe_auc(y,scores)
    if pooled is None: return {'status':'NOT_ESTIMABLE'}
    total=int(np.sum(y==1))*int(np.sum(y==0))
    within=0; credit=0.
    for q in np.unique(qi):
        m=qi==q; yy=y[m]; n=int(np.sum(yy==1))*int(np.sum(yy==0))
        if n:
            within+=n; credit+=n*safe_auc(yy,scores[m])
    between=total-within
    return {'status':'OK','pooled_auc':pooled,'total_comparisons':total,
            'within_comparisons':within,'between_comparisons':between,'within_weight':within/total,
            'within_auc':credit/within if within else None,
            'between_auc':float(np.clip((pooled*total-credit)/between,0,1)) if between else None}
