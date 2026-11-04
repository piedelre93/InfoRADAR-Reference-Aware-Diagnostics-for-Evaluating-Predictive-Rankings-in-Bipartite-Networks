#!/usr/bin/env python3
"""Paper-exact FMAP Monte Carlo replay and trace-by-trace verification.

Inputs are the original v0.4.1 Zenodo release ZIP and the LambdaRank
six-view source archive of 2026-10-30, supplied separately.  This script
compares every retained MCMC draw, not only final FMAP values.

The reference chain seeds, 250000 burn-in proposals, 1100 retained draws,
1600 thinning proposals, binning and cycle modes are read from the study's
original protocol.  This script makes no claim of equivalence of different
sampling schedules or candidate masks beyond these tested profiles.
"""
import argparse, csv, hashlib, io, json, math, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, norm
from mir_radar.fmap import bin_ids, setup_edges, percentiles, check_invariants, split_rhat
from mir_radar.fmap_cycles import cycle_sampler

ROOT='miR_RADAR_ZENODO/data/hmdd_v3_2/original_split_scores/'
ORIG='TCBB_LAMBDARANK_6_VIEWS_HMDDV32_2026_10_30/results/'
CASES=[('log2','all',0,2),('log2','2only',1,2),('log4','all',0,4)]


def original_rhat_ess(traces):
    """Rank Rhat and initial-positive-sequence bulk ESS: independently ported from original audit."""
    traces=np.asarray(traces,dtype=float)
    nchain,nsamp=traces.shape
    nhalf=nsamp//2
    x=np.concatenate((traces[:,:nhalf],traces[:,-nhalf:]),axis=0)
    m,n=x.shape
    def rn(z):
        rank=rankdata(z.ravel(),method='average')
        return norm.ppf((rank-.375)/(rank.size+.25)).reshape(z.shape)
    def calc(z):
        w=np.var(z,axis=1,ddof=1).mean()
        b=n*np.var(z.mean(axis=1),ddof=1)
        if w<1e-20:return 1. if b<1e-20 else float('inf')
        return math.sqrt(((n-1.)/n*w+b/n)/w)
    nr=rn(x)
    rh=max(calc(nr),calc(rn(np.abs(x-np.median(x)))))
    centered=nr-nr.mean(axis=1,keepdims=True)
    fft_size=1 << (2*n-1).bit_length()
    fft=np.fft.rfft(centered,n=fft_size,axis=1)
    ac=np.fft.irfft(fft*np.conj(fft),n=fft_size,axis=1)[:,:n]
    ac /= np.arange(n,0,-1)[None,:]
    mean_ac=ac.mean(axis=0)
    w=np.var(nr,axis=1,ddof=1).mean()
    v=((n-1)*w+n*np.var(nr.mean(axis=1),ddof=1)/1)/n
    if v<1e-20:return float(rh),float(m*n)
    rho=1-(w-mean_ac)/v
    rho[0]=1
    lag=1; tau=1.
    while lag+1<n:
        pair=rho[lag]+rho[lag+1]
        if pair<=0:break
        tau+=2*pair
        lag+=2
    return float(rh),float(np.clip(m*n/max(1.,tau),1,m*n))


def run(zenodo_zip,archive_zip,output_dir):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zenodo_zip) as zy,zipfile.ZipFile(archive_zip) as za:
        def zread(name):
            return zy.read(ROOT+name)
        def pairs(name):
            return np.loadtxt(io.BytesIO(zread(name)),delimiter=',',dtype=float).astype(np.int64)
        src=zread('LightGBM_LambdaRank_fullGIP_scores_853x591.npy')
        scores=np.load(io.BytesIO(src),allow_pickle=False)
        expected_shape=(853,591)
        if scores.shape!=expected_shape:
            raise AssertionError(f'Wrong benchmark scores: {scores.shape}')
        train=np.zeros(scores.shape,dtype=np.uint8)
        test=np.zeros(scores.shape,dtype=np.uint8)
        for a,idx in ((train,pairs('train_pos.csv')),(test,pairs('test_pos.csv'))):
            a[idx[:,0],idx[:,1]]=1
        assert int(train.sum())==9957 and int(test.sum())==2489
        assert not np.any(train&test)
        allowed=(1-train).astype(np.uint8)
        assert int(allowed.sum())==494166
        deg=train.sum(axis=0).astype(float)
        pscore=np.stack((percentiles(scores,allowed>0),percentiles(np.broadcast_to(deg,scores.shape),allowed>0)))
        observed=(pscore*test).sum(axis=(1,2))/int(test.sum())
        # Validate that the score payload is exactly identical to archived source file.
        legacy_score_file='TCBB_LAMBDARANK_6_VIEWS_HMDDV32_2026_10_30/results/dense_853x591_scores.npy'
        assert hashlib.sha256(src).digest()==hashlib.sha256(za.read(legacy_score_file)).digest(), 'Score source mismatch'
        chain_rows=[]; summaries=[]; all_pass=True
        for bin_name,mode_name,mode,base in CASES:
            orig_bytes=za.read(ORIG+f'FMAP_TRACE_{bin_name}_{mode_name}.npz')
            original=np.load(io.BytesIO(orig_bytes),allow_pickle=False)
            reference=original['traces']
            assert reference.shape==(4,1100,2),reference.shape
            assert np.allclose(observed,original['observed'],atol=1e-12,rtol=0)
            if (bin_name,mode_name)==('log2','all'):
                zen_trace=zy.read(ROOT+'LambdaRank_FMAP_extended_cycle_log2_chains.npz')
                assert np.array_equal(np.load(io.BytesIO(zen_trace))['traces'],reference), 'Zenodo and original source trace disagree'
            bins=bin_ids(deg,bin_name)
            edge=setup_edges(test,bins,cap=16)
            got=[]
            for chain in range(4):
                seed=20261030+base*1031+chain*37619+(mode==1)*137+1199
                samples,acc,proposed,end,_,changed=cycle_sampler(test,allowed,pscore,*edge,seed,250000,1100,1600,mode)
                reference_chain=reference[chain]
                max_difference=float(np.max(np.abs(samples-reference_chain)))
                exact=bool(np.array_equal(samples,reference_chain))
                conservation=check_invariants(test,end,allowed,bins)
                valid=all(conservation.values())
                count=int(acc.sum())
                fraction=float(np.mean(changed[test>0]))
                chain_rows.append(dict(profile=f'{bin_name}_{mode_name}',chain=chain,seed=seed,
                    exact_samples=exact,identical_scalar_draws=int(np.count_nonzero(samples==reference_chain)),
                    total_scalar_draws=int(samples.size),max_abs_difference=max_difference,
                    accepted=count,proposed=int(proposed.sum()),k2_accepted=int(acc[2]),
                    k3plus_accepted=int(acc[3:].sum()),fraction_observed_cells_touched=fraction,
                    all_constraints_preserved=valid))
                if not exact or not valid:all_pass=False
                got.append(samples)
            new=np.stack(got)
            for j,label in enumerate(['LightGBM_LambdaRank_six_views','disease_training_degree_prior']):
                rh,ess=original_rhat_ess(new[:,:,j])
                rh_toolkit=split_rhat(new[:,:,j])
                null_mean=float(new[:,:,j].mean())
                value=float(observed[j]-null_mean)
                tail=float((1+np.count_nonzero(new[:,:,j]>=observed[j]))/(1+new.shape[0]*new.shape[1]))
                mcse=float(np.std(new[:,:,j],ddof=1)/np.sqrt(ess))
                summaries.append(dict(profile=f'{bin_name}_{mode_name}',model=label,
                    observed=float(observed[j]),null_mean=null_mean,fmap_excess=value,
                    rhat=rh,rhat_toolkit=rh_toolkit,ess=ess,approx_mcse=mcse,
                    nominal_upper_tail=tail,n_samples=int(new.shape[0]*new.shape[1]),
                    all_draws_identical=bool(np.array_equal(new[:,:,j],reference[:,:,j])),
                    passes_mixing_screen=bool(rh<1.01 and ess>=400)))
                if not (rh<1.01 and ess>=400):all_pass=False
        source_params=json.loads(za.read(ORIG+'FMAP_PARAMETERS.json'))
        assert source_params['burn']==250000 and source_params['draws']==1100 and source_params['thin']==1600 and source_params['chains']==4
    results=dict(status='PASS' if all_pass else 'FAIL',reference_archive=str(archive_zip),
        zenodo_archive=str(zenodo_zip),score_sha256=hashlib.sha256(src).hexdigest(),
        dataset={'shape':list(scores.shape),'train_positives':int(train.sum()),
                 'heldout_positives':int(test.sum()),'eligible_cells':int(allowed.sum())},
        protocol={'burn':250000,'draws_per_chain':1100,'thin':1600,'chains':4,
                  'bin_modes':[f'{a}_{b}' for a,b,_,_ in CASES],
                  'seed_formula':'20261030 + base*1031 + chain*37619 + is_two_only*137 + 1199'},
        expected_unchanged=['exact same scores and training/test masks','same sample paths and accepted moves',
                            'stationarity does not establish independent biological validity'],
        summaries=summaries,chains=chain_rows)
    (output_dir/'FMAP_PAPER_EXACT_CERTIFICATION.json').write_text(json.dumps(results,indent=2)+'\n')
    for fn,rows in [('FMAP_CHAIN_REPLAY.csv',chain_rows),('FMAP_SUMMARY_REPLAY.csv',summaries)]:
        with (output_dir/fn).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps({'status':results['status'],'chains':len(chain_rows),
           'perfect_chains':sum(x['exact_samples'] for x in chain_rows),
           'identical_draws':sum(x['identical_scalar_draws'] for x in chain_rows),
           'total_draws':sum(x['total_scalar_draws'] for x in chain_rows),
           'max_abs_error':max(x['max_abs_difference'] for x in chain_rows),
           'summaries':summaries},indent=2))
    return 0 if all_pass else 1

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--zenodo-zip',required=True)
    p.add_argument('--original-archive',required=True)
    p.add_argument('--output',default='fmap_certification')
    args=p.parse_args()
    sys.exit(run(args.zenodo_zip,args.original_archive,args.output))
