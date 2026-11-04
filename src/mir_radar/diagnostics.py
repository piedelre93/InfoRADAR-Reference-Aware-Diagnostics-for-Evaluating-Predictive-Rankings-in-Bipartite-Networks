"""Paper-specified PDC and common-candidate exact-degree QAR."""
import numpy as np
from .metrics import tie_hits, safe_auc, sampled_pair_data


def pdc(ds, bootstraps=0, seed=7):
    data = sampled_pair_data(ds)
    if data is None:
        return {'status': 'NOT_ESTIMABLE', 'reason': 'Sampled background required for pooled AUROC'}
    qi, di, y, model = data
    qdeg, ddeg = ds.q_degree, ds.d_degree
    prior = np.log1p(ddeg[di].astype(float))
    offset = np.log1p(qdeg[qi].astype(float))
    a, b = safe_auc(y, prior), safe_auc(y, prior+offset)
    centered = model - np.array([np.mean(ds.scores[i, ds.allowed[i]]) for i in range(len(ds.query_ids))])[qi]
    out = {'status': 'OK', 'sampled_pairs': int(len(y)), 'positives': int(y.sum()),
           'background_pairs': int(len(y)-y.sum()),
           'degree_prior_auroc': a, 'degree_plus_query_auroc': b,
           'pdc_degree_reference': float(b-a),
           'model_pooled_auroc': safe_auc(y, model),
           'model_row_centered_auroc': safe_auc(y, centered),
           'pdc_model_row_centering': float(safe_auc(y, centered)-safe_auc(y, model)),
           'note': 'PDC degree reference uses log1p(training disease degree) + '
                   'log1p(training query degree) on the same fixed sampled labeled pairs. '
                   'Row-centering is a separate intervention on frozen scores.'}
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
        for j in donors:
            mask = ds.allowed[q] & ds.allowed[j]
            if not mask.any():
                continue
            labels = ds.test[q,mask]
            n += tie_hits(ds.scores[q,mask], labels, k)
            d += tie_hits(ds.scores[j,mask], labels, k)
            p += float(labels.sum())
        if len(donors):
            n/=len(donors)
            d/=len(donors)
            p/=len(donors)
        native+=n
        donor+=d
        retained+=p
        per.append({'query_id':str(ds.query_ids[q]), 'matched_donors':int(len(donors)),
                    'native_hits_common_mask':n, 'donor_hits_common_mask':d,
                    'retained_positives_common_mask':p,
                    'native_minus_donor_hits':n-d})
    out = {'status': 'OK' if donor > 0 else 'NOT_ESTIMABLE', 'k': k,
           'pool': pool, 'degree_match': degree_match, 'recipients':len(per),
           'ordered_donor_pairs':int(sum(len(v) for v in donor_map.values())),
           'original_heldout_positives_eligible':int(sum(ds.test[q].sum() for q in donor_map)),
           'average_retained_heldout_positives':retained,
           'native_hits':native, 'donor_hits':donor,
           'qar_ratio':float(native/donor) if donor else None,
           'native_minus_donor_hits':native-donor,
           'note':'Symmetric common-candidate mask removes training positives of BOTH recipient and donor. '
                  'Aggregation averages over matched donors within each recipient, then sums hits.'}
    if pool == 'all':
        out['provenance_warning'] = 'All-query donor pool differs from the original HMDD v3.2 sampled-test-panel pool.'
    return out, per


def qar_auc(ds, pool='test-panel', degree_match='exact', max_donors=0, seed=7):
    if ds.background is None:
        return {'status': 'NOT_ESTIMABLE', 'reason':'Requires sampled background pairs'}
    donors=donors_for(ds,pool,degree_match)
    rng=np.random.default_rng(seed)
    native=[]; donor=[]
    for q, js in donors.items():
        if max_donors and len(js)>max_donors:
            js=np.sort(rng.choice(js,size=max_donors,replace=False))
        # QAR-AUC is a distinct sampled-pair reassignment estimand, not QAR@K.
        idx=np.flatnonzero(ds.test[q] | ds.background[q])
        y=ds.test[q,idx].astype(int)
        if len(np.unique(y))<2:
            continue
        val=safe_auc(y,ds.scores[q,idx])
        dscores=[safe_auc(y,ds.scores[j,idx]) for j in js]
        dscores=[v for v in dscores if v is not None]
        if dscores:
            native.append(val)
            donor.append(float(np.mean(dscores)))
    if not donor or np.mean(donor)==0:
        return {'status':'NOT_ESTIMABLE','reason':'Insufficient two-class recipient/donor comparisons'}
    return {'status':'OK','recipients':len(donor), 'native_auroc_mean':float(np.mean(native)),
            'donor_auroc_mean':float(np.mean(donor)),
            'qar_auc_ratio':float(np.mean(native)/np.mean(donor)),
            'qar_auc_difference':float(np.mean(native)-np.mean(donor)),
            'note':'Distinct QAR-AUC sampled-pair score-row exchange; preserves recipient test labels.'}
