#!/usr/bin/env python3
"""Independent replay gate on ORIGINAL HMDD v3.2 reference ZIP (not bundled)."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from mir_radar.io import Dataset
from mir_radar.diagnostics import qar, pdc
from mir_radar.fmap import percentiles

EXPECTED={
    'pdc':0.0910602068950711,
    'qar_binary':1.108789517014894,
    'qar_lambdarank':1.0836240219073632,
    'qar_recipients':503,
    'qar_pairs':22471,
    'fmap_lambdarank_observed':0.8742479418767246,
    'fmap_degree_prior_observed':0.8651724551884361,
}


def main():
    p=argparse.ArgumentParser(description='Compare toolkit outputs with deposited paper-exact original split')
    p.add_argument('--zenodo-zip',required=True,help='v0.4.1rc ZIP, not a split .part file')
    a=p.parse_args()
    result={'expected':EXPECTED,'observed':{},'checks':{}}
    with zipfile.ZipFile(a.zenodo_zip) as z:
        names=z.namelist()
        prefix=next(x.rsplit('train_pos.csv',1)[0] for x in names if x.endswith('/original_split_scores/train_pos.csv'))
        def arr(n):
            with z.open(prefix+n) as f:
                return np.load(f,allow_pickle=False) if n.endswith('.npy') else np.loadtxt(f,delimiter=',',dtype=float).astype(int)
        tr, te, bg=[arr(x) for x in ('train_pos.csv','test_pos.csv','test_neg.csv')]
        shape=(853,591)
        t=np.zeros(shape,dtype=bool);t[tr[:,0],tr[:,1]]=1
        e=np.zeros(shape,dtype=bool);e[te[:,0],te[:,1]]=1
        b=np.zeros(shape,dtype=bool);b[bg[:,0],bg[:,1]]=1
        q=np.array([str(i) for i in range(shape[0])])
        d=np.array([str(i) for i in range(shape[1])])
        for label, filename in (
            ('binary','LightGBM_Binary_fullGIP_scores_853x591.npy'),
            ('lambdarank','LightGBM_LambdaRank_fullGIP_scores_853x591.npy')):
            score=arr(filename)
            ds=Dataset(score,q,d,t,e,b,~t,{})
            aqar,_=qar(ds,k=50,pool='test-panel',degree_match='exact')
            apdc=pdc(ds, degree_scale="log1p", center_scope="eligible")
            result['observed']['qar_'+label]=aqar['qar_ratio']
            result['observed']['pdc']=apdc['pdc_degree_reference']
            result['checks']['qar_'+label]=bool(abs(aqar['qar_ratio']-EXPECTED['qar_'+label])<1e-10)
            result['checks'][label+'_nrecipients']=bool(aqar['recipients']==EXPECTED['qar_recipients'])
            result['checks'][label+'_donor_pairs']=bool(aqar['ordered_donor_pairs']==EXPECTED['qar_pairs'])
            if label=='lambdarank':
                result['observed']['fmap_lambdarank_observed']=float(percentiles(score,~t)[e].mean())
                prior=np.broadcast_to(np.log1p(t.sum(axis=0)),shape)
                result['observed']['fmap_degree_prior_observed']=float(percentiles(prior,~t)[e].mean())
        result['checks']['pdc']=bool(abs(result['observed']['pdc']-EXPECTED['pdc'])<1e-11)
        for metric in ('fmap_lambdarank_observed','fmap_degree_prior_observed'):
            result['checks'][metric]=bool(abs(result['observed'][metric]-EXPECTED[metric])<1e-11)
    print(json.dumps(result,indent=2))
    if not all(result['checks'].values()):
        sys.exit(1)

if __name__=='__main__':
    main()
