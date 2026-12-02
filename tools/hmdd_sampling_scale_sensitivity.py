#!/usr/bin/env python3
"""Independent resampling sensitivity, NOT exact replay of the archived draws.
Uses the archived positive folds and dense frozen scores; both scales are
computed on the same freshly sampled negatives, with a documented seed.
"""
import argparse, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from mir_radar.metrics import safe_auc

def run(archive,out,seed):
    out.mkdir(parents=True,exist_ok=False); rows=[];rng=np.random.default_rng(seed)
    with zipfile.ZipFile(archive) as z:
        def nested(name):return zipfile.ZipFile(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('/'+name)))))
        with nested('HMDDV2_FOLDS_RECOVERED.zip') as f,nested('HMDD_ORIGINAL_PUBLISHED_SCORES.zip') as s:
            for k in range(1,6):
                tr=pd.read_csv(f.open(f'folds/fold_{k}/train_original.csv'));te=pd.read_csv(f.open(f'folds/fold_{k}/test_original.csv'))
                shape=(495,383);nr,nc=shape
                def mask(df,label):
                    a=np.zeros(shape,bool);d=df[df.label==label];a[d.miRNA,d.disease]=True;return a
                train,test,bg=mask(tr,1),mask(te,1),mask(te,0);unann=~(train|test)
                qdeg=train.sum(1);ddeg=train.sum(0);pos=np.flatnonzero(test.ravel());n=len(pos); y=np.r_[np.ones(n,int),np.zeros(n,int)]
                pool=np.flatnonzero(unann.ravel());qrows=[(q,np.flatnonzero(test[q]),np.flatnonzero(unann[q])) for q in np.flatnonzero(test.any(1))]
                scores={m:np.loadtxt(s.open(next(n for n in s.namelist() if n.startswith(m+'_') and n.lower().endswith(f'fold_{k}.txt')))).ravel() for m in ['HiSHANMDA','NIMCGCN']}
                def compute(protocol,rep,neg):
                    assert len(neg)==n and len(np.unique(neg))==n and unann.ravel()[neg].all()
                    ids=np.r_[pos,neg];q,d=ids//nc,ids%nc;prior=ddeg[d];base=safe_auc(y,prior);a=safe_auc(y,prior+qdeg[q])-base;b=safe_auc(y,np.log1p(prior)+np.log1p(qdeg[q]))-base
                    rows.append(dict(fold=k,protocol=protocol,replicate=rep,seed=seed,degree_AUROC=base,PDC_raw=a,PDC_log1p=b,**{m:safe_auc(y,v[ids]) for m,v in scores.items()}))
                compute('archived',0,np.flatnonzero(bg.ravel()))
                for protocol,reps in [('global_uniform',200),('same_query',200),('same_query_nearest_degree',40)]:
                    for rep in range(reps):
                        if protocol=='global_uniform':neg=rng.choice(pool,n,replace=False)
                        else:
                            result=[]
                            for q,p,b in qrows:
                                if len(b)<len(p):raise ValueError('Not enough unique same-query background')
                                if protocol=='same_query':result.extend(q*nc+rng.choice(b,len(p),replace=False))
                                else:
                                    remaining=b.copy()
                                    for c in rng.permutation(p):
                                        diff=np.abs(ddeg[remaining]-ddeg[c]);j=rng.choice(np.flatnonzero(diff==diff.min()));result.append(q*nc+remaining[j]);remaining=np.delete(remaining,j)
                            neg=np.asarray(result)
                        compute(protocol,rep,neg)
    df=pd.DataFrame(rows);df.to_csv(out/'replicates.csv',index=False)
    fm=df.groupby(['protocol','fold']).mean(numeric_only=True);means=fm.drop(columns=['replicate','seed']).groupby('protocol').mean();means.to_csv(out/'means.csv');print(means.to_string());print('Independent resampling; not archived seed replay.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,default=Path('sampling_scale_check'));p.add_argument('--seed',type=int,default=20261202);a=p.parse_args();run(a.archive,a.output,a.seed)
