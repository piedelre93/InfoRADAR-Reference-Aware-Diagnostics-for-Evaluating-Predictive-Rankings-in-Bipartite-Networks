"""Command-line interface and machine-readable reproducibility reports."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from . import __version__
from .io import load_dataset, load_predictions
from .metrics import retrieval, discriminations, exact_degree_auroc, pa_overlap, spearman_rows
from .diagnostics import pdc, qar, qar_auc
from .fmap import fmap
from .comparators import edge_swap_prior, colipe_inspired
from .reference_comparators import colipe_dataset, grouped_xswap_independent, zietz_analytical_edge_prior


def _sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_json(obj):
    if isinstance(obj,np.ndarray):
        return _safe_json(obj.tolist())
    if isinstance(obj,np.generic):
        return _safe_json(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):
        return None
    if isinstance(obj,dict):
        return {str(k):_safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _write_json(path, value):
    with open(path,'w',encoding='utf-8') as f:
        json.dump(_safe_json(value),f,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)
        f.write('\n')


def _write_rows(path, rows):
    if not rows:
        return
    names=list(rows[0].keys())
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader();w.writerows(rows)


def evaluate(args):
    ds=load_dataset(args.scores,args.train,args.test,background=args.background,
       eligibility=args.eligibility,query_ids=args.query_ids,candidate_ids=args.candidate_ids,
       max_dense_gib=args.max_dense_gib)
    dest=Path(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    ks=sorted(set(int(v) for v in args.ks.split(',') if v.strip()))
    if not ks or min(ks)<1:
        raise ValueError('--ks must contain positive integers')
    r, rrows=retrieval(ds,ks)
    discr, arows=discriminations(ds)
    qr, qrows=qar(ds,k=args.qar_k,pool=args.donor_pool,
       degree_match=args.donor_match,max_donors=args.max_donors,seed=args.seed)
    result={
       'toolkit':{'name':'miR-RADAR','version':__version__,
                   'profile':'reference-aware post-hoc audit; independently auditable settings'},
       'input':{**ds.source,'n_train':int(ds.train.sum()),'n_test':int(ds.test.sum()),
                'n_background':int(ds.background.sum()) if ds.background is not None else None,
                'n_allowed':int(ds.allowed.sum())},
       'retrieval':r,
       'sampled_pair_discrimination':discr,
       'pdc':pdc(ds,bootstraps=args.pdc_bootstraps,seed=args.seed, degree_scale=args.pdc_degree_scale, center_scope=args.pdc_center_scope),
       'qar_at_k':qr,
       'qar_auc':qar_auc(ds,pool=args.donor_pool,degree_match=args.donor_match,
                          max_donors=args.max_donors,seed=args.seed),
       'exact_degree_auc':exact_degree_auroc(ds,mode='exact'),
       'log2_degree_auc':exact_degree_auroc(ds,mode='log2'),
       'preferential_attachment_overlap':pa_overlap(ds,ks),
       'degree_matched_row_spearman':spearman_rows(ds,max_pairs=args.row_pairs,seed=args.seed)
    }
    _write_rows(dest/'per_query_retrieval.csv',rrows)
    _write_rows(dest/'per_query_sampled_auc.csv',arows)
    _write_rows(dest/'per_query_qar.csv',qrows)
    if args.colipe_bias:
        result['colipe_original_formula_compatible'] = colipe_dataset(
            ds,universe=args.colipe_universe,seed=args.seed,
            tie_repeats=args.colipe_tie_repeats)
    if args.colipe_inspired:
        result['colipe_aware_inspired']=colipe_inspired(ds,ks=ks,degree_cutoff=args.degree_cutoff)
    if args.xswap:
        xresult, xprior=edge_swap_prior(ds,permutations=args.xswap_permutations,
                                attempts_per_edge=args.xswap_attempts_per_edge,seed=args.seed)
        result['xswap_style_prior']=xresult
        if xprior is not None:
            np.savez_compressed(dest/'edge_swap_prior.npz',scores=xprior,
                    query_ids=ds.query_ids,candidate_ids=ds.candidate_ids)
    if args.xswap_grouped:
        xgroup, gprior = grouped_xswap_independent(
            ds,permutations=args.xswap_grouped_permutations,
            attempts_per_edge=args.xswap_attempts_per_edge,seed=args.seed)
        result['xswap_degree_grouped_independent'] = xgroup
        if gprior is not None:
            np.savez_compressed(dest/'xswap_degree_grouped_prior.npz',scores=gprior,
                zietz_analytical_scores=zietz_analytical_edge_prior(
                    ds.q_degree[:,None],ds.d_degree[None,:],int(ds.train.sum())),
                query_ids=ds.query_ids,candidate_ids=ds.candidate_ids)
    if args.fmap:
        fr, tr=fmap(ds,bins=args.fmap_bins,burn=args.fmap_burn,draws=args.fmap_draws,
                  thin=args.fmap_thin,chains=args.fmap_chains,seed=args.seed,
                  max_cycle=args.fmap_max_cycle,threshold=args.degree_cutoff,
                  raw_traces=args.fmap_traces)
        result['fmap']=fr
        if tr is not None:
            np.savez_compressed(dest/'fmap_traces.npz',traces=tr)
    paths=[args.scores,args.train,args.test,args.background,args.eligibility,
           args.query_ids,args.candidate_ids]
    result['provenance']={str(p):_sha256(p) for p in paths if p is not None}
    result['interpretation']={
       'pdc':'PDC is an AUROC contrast under a stated score intervention on fixed sampled pairs.',
       'qar':'QAR@K uses matched donor rankings on symmetric eligible candidate masks.',
       'fmap':'FMAP is a conditional fixed-margin MCMC estimate, not an ordinary AUROC.',
       'auroc':'Sampled unannotated pairs are evaluation backgrounds, not experimentally validated negatives.',
       'coLiPE_XSwap':'Formula-compatible CoLiPE and independent grouped XSwap are NOT upstream executables.',
       'paper_exact_status':'Protocol-oriented candidate implementation; numerical reproduction gate remains to be completed.'}
    _write_json(dest/'summary.json',result)
    _write_json(dest/'run_config.json',vars(args))
    print(f'OK: {ds.scores.shape[0]} queries x {ds.scores.shape[1]} candidates; {len(rrows)} retrieved query rows')
    print('Results:',dest/'summary.json')
    if args.fmap and result['fmap']['status']=='LOW_MOBILITY':
        print('WARNING: FMAP low mobility, examine chain diagnostics and increase sampling',file=sys.stderr)
    return result


def make_demo(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    nq,nd=args.queries,args.candidates
    if nq<1 or nd<4:
        raise ValueError('Demo requires >=1 query and >=4 candidates')
    qi=[f'miR-{i:03d}' for i in range(nq)]
    di=[f'disease-{i:03d}' for i in range(nd)]
    scores=rng.normal(size=(nq,nd))
    import pandas as pd
    pd.DataFrame(scores,index=qi,columns=di).rename_axis('query_id').to_csv(out/'scores.csv')
    train=[];test=[];bg=[]
    for r in range(nq):
        order=rng.permutation(nd)
        train.append((qi[r],di[order[0]]))
        test.append((qi[r],di[order[1]]))
        for col in order[2:4]:
            bg.append((qi[r],di[col]))
    for filename,rows in (('train.csv',train),('test.csv',test),('background.csv',bg)):
        pd.DataFrame(rows,columns=['query_id','candidate_id']).to_csv(out/filename,index=False)
    print('Example created:',out,'matrix shape',nq,'x',nd)


def main(argv=None):
    p=argparse.ArgumentParser(prog='mir-radar',description='Variable-shape reference-aware association-ranking toolkit')
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('make-demo',help='Generate small example (arbitrary matrix dimensions)')
    demo.add_argument('--queries',type=int,default=12)
    demo.add_argument('--candidates',type=int,default=20)
    demo.add_argument('--seed',type=int,default=7)
    demo.add_argument('--output',default='demo')
    run=sub.add_parser('evaluate',help='Evaluate score matrix with train/test edge lists')
    for opt in ('scores','train','test'):
        run.add_argument('--'+opt,required=True)
    for opt in ('background','eligibility','query-ids','candidate-ids'):
        run.add_argument('--'+opt,default=None)
    run.add_argument('--output',required=True)
    run.add_argument('--max-dense-gib',type=float,default=4.0)
    run.add_argument('--ks',default='10,20,50')
    run.add_argument('--qar-k',type=int,default=50)
    run.add_argument('--donor-pool',choices=('test-panel','test-positive','all'),default='test-panel')
    run.add_argument('--donor-match',choices=('exact','quartile'),default='exact')
    run.add_argument('--max-donors',type=int,default=0,help='0 = all eligible matched donors')
    run.add_argument('--pdc-degree-scale',choices=('raw','log1p'),default='raw',help='raw = current manuscript; log1p = legacy replay')
    run.add_argument('--pdc-center-scope',choices=('all','eligible'),default='all')
    run.add_argument('--pdc-bootstraps',type=int,default=0)
    run.add_argument('--row-pairs',type=int,default=500)
    run.add_argument('--degree-cutoff',type=int,default=8)
    run.add_argument('--seed',type=int,default=7)
    run.add_argument('--colipe-inspired',action='store_true')
    run.add_argument('--colipe-bias',action='store_true',help='ComputeBias.m-compatible global-rank PA bias')
    run.add_argument('--colipe-universe',choices=('all-eligible','sampled-test'),default='all-eligible')
    run.add_argument('--colipe-tie-repeats',type=int,default=16)
    run.add_argument('--xswap',action='store_true',help='In-house direct (ungrouped) edge prior')
    run.add_argument('--xswap-grouped',action='store_true',help='Independent degree-grouped XSwap-style prior')
    run.add_argument('--xswap-grouped-permutations',type=int,default=100)
    run.add_argument('--xswap-permutations',type=int,default=100)
    run.add_argument('--xswap-attempts-per-edge',type=int,default=20)
    run.add_argument('--fmap',action='store_true',help='Run conditional MCMC (cost scales with graph and sampler)')
    run.add_argument('--fmap-bins',choices=('none','exact','log2','log4'),default='log2')
    run.add_argument('--fmap-burn',type=int,default=15000)
    run.add_argument('--fmap-draws',type=int,default=100)
    run.add_argument('--fmap-thin',type=int,default=400)
    run.add_argument('--fmap-chains',type=int,default=4)
    run.add_argument('--fmap-max-cycle',type=int,default=0,help='0 = all feasible lengths; positive = capped support')
    run.add_argument('--fmap-traces',action='store_true')
    from .guided import add_parser, run_guided
    add_parser(sub)
    from . import reproduce
    reproduce.add_parser(sub)
    a=p.parse_args(argv)
    try:
        if a.command=='make-demo':
            make_demo(a)
        elif a.command=='reproduce':
            reproduce.run(a)
        elif a.command in ('analyze','example','check'):
            run_guided(a)
        else:
            if any(getattr(a,n)<0 for n in ('fmap_burn','fmap_draws','fmap_thin','fmap_chains',
                   'xswap_permutations','xswap_grouped_permutations','xswap_attempts_per_edge','pdc_bootstraps')):
                raise ValueError('Sampler and count arguments cannot be negative')
            if a.fmap and (a.fmap_draws<1 or a.fmap_thin<1 or a.fmap_chains<2):
                raise ValueError('FMAP requires >=1 draw/chain, >=1 thin and >=2 chains')
            if a.fmap_max_cycle != 0 and a.fmap_max_cycle<2:
                raise ValueError('FMAP max cycle must be 0 (all lengths) or >=2')
            if a.colipe_bias and a.colipe_tie_repeats<1:
                raise ValueError('CoLiPE tie repetitions must be positive')
            if a.xswap_grouped and (a.xswap_grouped_permutations<1 or a.xswap_attempts_per_edge<1):
                raise ValueError('Grouped XSwap sampling requires positive sampling counts')
            if a.xswap and (a.xswap_permutations<1 or a.xswap_attempts_per_edge<1):
                raise ValueError('Edge swap sampling requires positive sampling counts')
            evaluate(a)
    except (ValueError,KeyError,MemoryError,OSError) as ex:
        p.error(str(ex))

if __name__=='__main__':
    main()
