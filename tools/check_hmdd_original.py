#!/usr/bin/env python3
"""Check deterministic original-split HMDD v3.2 results from supplied audit archive."""
import argparse,io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from mir_radar.io import Dataset
from mir_radar.diagnostics import pdc,qar
from mir_radar.metrics import retrieval,discriminations
from mir_radar.fmap import percentiles

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,default=Path('hmdd_parity.csv'));a=p.parse_args()
    records=[]
    with zipfile.ZipFile(a.archive) as z:
        names=z.namelist(); root=next(n.split('/')[0] for n in names if n.endswith('/results/dense_853x591_scores.npy'))+'/'
        shape=(853,591);m=[]
        for file in ('train_pos.csv','test_pos.csv','test_neg.csv'):
            pairs=np.loadtxt(io.BytesIO(z.read(root+'source_data/MHMDA-master/train_test/'+file)),delimiter=',').astype(int)
            mask=np.zeros(shape,bool);mask[pairs[:,0],pairs[:,1]]=True;m.append(mask)
        tr,te,bg=m;assert (tr.sum(),te.sum(),bg.sum())==(9957,2489,2489)
        for label,file,expected in [('Binary','reference_binary/input/dense_853x591_scores.npy',{'AUROC':.9565,'macro_AUROC':.9232,'QAR50':1.108789517014894,'recipients':503,'comparisons':22471}),('LambdaRank','results/dense_853x591_scores.npy',{'AUROC':.8694,'macro_AUROC':.9226,'QAR50':1.0836240219073632,'recipients':503,'comparisons':22471})]:
            s=np.load(io.BytesIO(z.read(root+file)),allow_pickle=False);ds=Dataset(s,np.arange(shape[0]),np.arange(shape[1]),tr,te,bg,~tr,{})
            d,_=discriminations(ds);q,_=qar(ds,k=50);r,_=retrieval(ds,[50]);pdx=pdc(ds)
            vals={'AUROC':d['sampled_pooled_auroc'],'macro_AUROC':d['within_query_auroc_macro'],'QAR50':q['qar_ratio'],'recipients':q['recipients'],'comparisons':q['ordered_donor_pairs']}
            for k,v in vals.items():
                target=expected[k];tol=5.00001e-5 if k in ('AUROC','macro_AUROC') else 1e-10
                records.append(dict(model=label,metric=k,computed=v,expected=target,tolerance=tol,passed=abs(v-target)<tol))
            print(label,vals,'Recall50',r['metrics']['recall@50'],'raw degree PDC',pdx['pdc_degree_reference'],flush=True)
    out=pd.DataFrame(records);out.to_csv(a.output,index=False);print(f'{out.passed.sum()}/{len(out)} passed')
    if not out.passed.all():raise SystemExit(1)
if __name__=='__main__':main()
