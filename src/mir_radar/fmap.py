"""Fixed-margin association placement (FMAP), preserving row/column and bin margins."""
import numpy as np
from scipy.stats import rankdata, norm
from .fmap_cycles import cycle_sampler


def percentiles(scores, allowed):
    """Percentile=1 for top-ranked candidate; averaged ranks for ties; per recipient."""
    # Use ascending midranks instead of negating scores. The equivalent
    # expression is safe for unsigned integer degree references and large ints.
    scores=np.asarray(scores)
    out=np.zeros_like(scores,dtype=float)
    for q in range(len(scores)):
        idx=np.flatnonzero(allowed[q])
        if len(idx) > 1:
            out[q,idx]=(rankdata(scores[q,idx],method='average')-1)/(len(idx)-1)
        elif len(idx) == 1:
            out[q,idx]=np.nan
    return out


def bin_ids(degrees, scheme):
    degrees=np.asarray(degrees,dtype=float)
    if scheme == 'exact':
        return degrees.astype(np.int32)
    if scheme in ('log2','log4'):
        return np.floor(np.log1p(degrees)/np.log(int(scheme[-1]))).astype(np.int32)
    if scheme == 'none':
        return np.zeros(len(degrees),dtype=np.int32)
    raise ValueError('FMAP bins must be none, exact, log2 or log4')


def setup_edges(initial, bins, cap=16):
    row=[]; col=[]; starts=[]; sizes=[]; caps=[]; cum=[]; count=0
    for b in sorted(np.unique(bins)):
        coords=np.argwhere(initial & (bins[None,:]==b)).astype(np.int32)
        starts.append(count)
        sizes.append(len(coords))
        count+=len(coords)
        if len(coords):
            row.extend(coords[:,0]);col.extend(coords[:,1])
        bound=min(len(np.unique(coords[:,0])),len(np.unique(coords[:,1]))) if len(coords) else 0
        caps.append(min(cap,bound) if cap else bound)
        cum.append(count)
    return (np.asarray(row,dtype=np.int32), np.asarray(col,dtype=np.int32),
            np.asarray(starts,dtype=np.int32),np.asarray(sizes,dtype=np.int32),
            np.asarray(caps,dtype=np.int32),np.asarray(cum,dtype=np.float64))


def check_invariants(initial, final, allowed, bins):
    out={
      'row_margins':bool(np.array_equal(initial.sum(axis=1),final.sum(axis=1))),
      'column_margins':bool(np.array_equal(initial.sum(axis=0),final.sum(axis=0))),
      'allowed_cells':bool(np.all(~final | allowed)),
      'row_by_bin_margins':bool(all(np.array_equal(initial[:,bins==v].sum(axis=1),final[:,bins==v].sum(axis=1)) for v in np.unique(bins)))
    }
    return out


def split_rhat(chains):
    """Diagnostic split rank-Rhat, using folded rank normalization, if available."""
    a=np.asarray(chains,dtype=float)
    if a.ndim != 2 or a.shape[0]<2 or a.shape[1]<8:
        return None
    if np.ptp(a) <= 1e-14: return None
    h=a.shape[1]//2
    split=np.vstack((a[:,:h],a[:,-h:]))
    def calc(x):
        w=float(np.mean(np.var(x,axis=1,ddof=1)))
        b=float(x.shape[1]*np.var(np.mean(x,axis=1),ddof=1))
        if w < 1e-20:
            return 1. if b<1e-20 else float('inf')
        return float(np.sqrt((x.shape[1]-1)/x.shape[1]+b/(x.shape[1]*w)))
    def rn(x):
        r=rankdata(x.ravel(),method='average')
        return norm.ppf((r-.375)/(r.size+.25)).reshape(x.shape)
    return max(calc(rn(split)),calc(rn(np.abs(split-np.median(split)))))


def mean_mc_diagnostics(chains):
    """Approximate split-chain mean ESS and MCSE; Geyer positive/monotone pairs.

    This is numerical precision of the reference mean, not biological uncertainty.
    Constant traces have undefined diagnostics (they do not demonstrate mixing).
    """
    a=np.asarray(chains,dtype=float)
    if a.ndim != 2 or a.shape[0]<2 or a.shape[1]<8 or not np.isfinite(a).all() or np.ptp(a)<=1e-14:
        return {'mean_ess_approx':None,'mean_mcse_approx':None}
    h=a.shape[1]//2; x=np.vstack((a[:,:h],a[:,-h:]))
    w=float(np.mean(np.var(x,axis=1,ddof=1)))
    vp=(h-1)/h*w+float(np.var(x.mean(axis=1),ddof=1))
    if vp<=0: return {'mean_ess_approx':None,'mean_mcse_approx':None}
    z=x-x.mean(axis=1,keepdims=True)
    ft=np.fft.rfft(z,n=2*h,axis=1)
    ac=np.fft.irfft(ft*ft.conj(),n=2*h,axis=1)[:,:h].mean(axis=0)/h
    rho=1-(w-ac)/vp;rho[0]=1
    pairs=[]
    for i in range(0,h-1,2):
        val=float(rho[i]+rho[i+1])
        if val<=0: break
        pairs.append(min(val,pairs[-1]) if pairs else val)
    tau=max(1.,-1+2*sum(pairs))
    ess=max(1.,min(float(x.size),float(x.size/tau)))
    return {'mean_ess_approx':ess,'mean_mcse_approx':float(np.sqrt(vp/ess))}


def fmap(ds, bins='log2', burn=15000, draws=100, thin=400, chains=4,
         seed=7, max_cycle=0, threshold=8, raw_traces=False):
    initial=ds.test.astype(np.uint8)
    allowed=ds.allowed.astype(np.uint8)
    if int(initial.sum()) <= 0:
        return {'status':'NOT_ESTIMABLE','reason':'No test positives'}, None
    if np.any((ds.allowed.sum(axis=1)<2) & ds.test.any(axis=1)):
        return {"status":"NOT_ESTIMABLE","reason":"Held-out query with fewer than two eligible candidates"}, None
    b=bin_ids(ds.d_degree,bins)
    edge=setup_edges(initial,b,cap=max_cycle)
    pct=percentiles(ds.scores,ds.allowed)
    pct=np.nan_to_num(pct)  # singleton rows without held-out links cannot enter the reference
    low=np.asarray(ds.d_degree <= threshold)
    components=[pct, pct*low[None,:],pct*(~low)[None,:]]
    stacked=np.asarray(components,dtype=np.float64)
    denominator=np.array([int(initial.sum()),int(initial[:,low].sum()),int(initial[:,~low].sum())])
    obs=np.array([np.sum(component*initial)/max(1,n) for component,n in zip(stacked,denominator)])
    traces=[]; diagnostics=[]
    for c in range(chains):
        seed_c=seed + 104729*c
        sampled, accepted, proposed, final, _, changed = cycle_sampler(
            initial,allowed,stacked,*edge,seed_c,int(burn),int(draws),int(thin),0)
        conservation=check_invariants(initial,final,allowed,b)
        if not all(conservation.values()):
            raise RuntimeError(f'FMAP sampler violates constraints: {conservation}')
        scales=np.where(denominator>0, initial.sum()/np.maximum(1,denominator), np.nan)
        sampled*=scales[None,:]
        traces.append(sampled)
        diagnostics.append({'chain':c,'seed':seed_c,'accepted':int(accepted.sum()),
          'accepted_k2':int(accepted[2]), 'accepted_k3':int(accepted[3]),
          'accepted_k4plus':int(accepted[4:].sum()),
          'proposals':int(proposed.sum()),
          'acceptance':float(accepted.sum()/max(1,int(proposed.sum()))),
          'fraction_observed_cells_touched':float(np.mean(changed[initial>0])),
          'conservation':conservation})
    tr=np.asarray(traces)
    # Zero-mobility chains must not manufacture a plausible FMAP=0 estimate.
    naccepted=int(sum(x['accepted'] for x in diagnostics))
    moved_all=all(c['accepted']>0 for c in diagnostics)
    null=np.array([float(np.mean(tr[:,:,i])) if moved_all and denominator[i]>0 else np.nan for i in range(3)])
    obs=np.where(denominator>0,obs,np.nan)
    delta=obs-null
    effect={name: {'observed_mean_percentile':float(obs[i]) if np.isfinite(obs[i]) else None,
                   'null_mean_percentile':float(null[i]) if np.isfinite(null[i]) else None,
                   'fmap_excess':float(delta[i]) if np.isfinite(delta[i]) else None,
                   'n_heldout':int(denominator[i]),
                   'rhat':split_rhat(tr[:,:,i]) if np.isfinite(tr[:,:,i]).all() else None,
                   **mean_mc_diagnostics(tr[:,:,i])}
            for i,name in enumerate(('overall', f'degree_le_{threshold}',f'degree_gt_{threshold}'))}
    if np.isfinite(delta[1]) and np.isfinite(delta[2]):
        effect['low_minus_high_fmap_excess']=float(delta[1]-delta[2])
    output={'status':'OK' if moved_all else 'LOW_MOBILITY',
            'reference':'fixed row/column margins, row-by-candidate-degree-bin counts, eligibility masks',
            'cycle_support':'all feasible lengths' if max_cycle==0 else 'capped; connectivity not guaranteed for arbitrary masks',
            'bins':bins,'n_heldout':int(initial.sum()),'n_eligible_cells':int(allowed.sum()),
            'effects':effect,'chains':diagnostics,
            'settings':{'burn':burn,'draws_per_chain':draws,'thin':thin,'chains':chains,
                        'seed':seed,'max_cycle':max_cycle,'threshold':threshold},
            'note':'Conditional MCMC estimate; inspect chain acceptance, Rhat, approximate mean ESS and MCSE. '
                   'No estimate is reported if a chain has zero accepted moves; disconnected components or poor mixing need investigation. '
                   'Strata are contributions under the same joint reference, NOT separate low/high stratum references used in the manuscript. '
                   'Exact manuscript numbers also depend on original masks and sampler schedule.'}
    if raw_traces:
        return output, tr
    return output, None
