#!/usr/bin/env python3
"""Deterministic cross-check against the supplied RNAmigos2 release (no retraining).
Usage: python tools/check_rna_frozen.py /path/to/extracted/RNA-release
FMAP compares observed placement only; MCMC-null replay is a separate gate.
"""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from mir_radar.io import load_predictions
from mir_radar.diagnostics import pdc, qar, qar_auc
from mir_radar.metrics import retrieval, discriminations
from mir_radar.fmap import percentiles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('release',type=Path);p.add_argument('--output',type=Path,default=Path('rna_parity.csv'))
    a=p.parse_args(); r=a.release/'RNAMIGOS2_CYCLE3'/'results'
    s=pd.read_csv(r/'frozen_scores.csv.gz',float_precision='round_trip')
    f=pd.read_csv(r/'observed_native_graph.csv')
    ref=f.loc[f.structural_partition!='test',['cluster','LIGAND_SMILES']].drop_duplicates().rename(columns={'cluster':'query_id','LIGAND_SMILES':'candidate_id'})
    expected=pd.read_csv(a.release/'documentation'/'primary_results.csv').set_index('model')
    dref=pd.read_csv(r/'ligand_reference.csv').set_index('smiles').development_cluster_observed_degree
    records=[]
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp);ref.to_csv(t/'known.csv',index=False)
        for model in ['aff_0','aff_1','aff_42','rdock','ligand_degree']:
            score=s[model] if model!='ligand_degree' else s.smiles.map(dref)
            pred=pd.DataFrame(dict(query_id=s.pocket_id,candidate_id=s.smiles,score=score,label=s.is_active.astype(int)))
            pred.to_csv(t/'pred.csv',index=False)
            ds=load_predictions(t/'pred.csv',t/'known.csv')
            assert int(ds.allowed.sum())==49400 and int(ds.test.sum())==79 and len(ds.query_ids)==65
            assert np.all(ds.q_degree==0) and np.array_equal(ds.d_degree,dref.reindex(ds.candidate_ids).to_numpy())
            rmetrics,_=retrieval(ds,[10,20,50]);disc,_=discriminations(ds);pmetrics=pdc(ds,center_scope='eligible')
            values={'pooled_AUROC':disc['sampled_pooled_auroc'],'macro_AUROC':disc['within_query_auroc_macro'],
              'transformed_pooled_AUROC':pmetrics['model_row_centered_auroc'] if model!='ligand_degree' else pmetrics['degree_plus_query_auroc'],
              'PDC':pmetrics['pdc_model_row_centering'] if model!='ligand_degree' else pmetrics['pdc_degree_reference'],
              'QAR_AUC':qar_auc(ds)['qar_auc_ratio'],'FMAP_observed':float(percentiles(ds.scores,ds.allowed)[ds.test].mean())}
            for k in (10,20,50):
                values[f'Recall{k}']=rmetrics['metrics'][f'recall@{k}'];values[f'QAR{k}']=qar(ds,k=k)[0]['qar_ratio']
            for metric,val in values.items():
                target=float(expected.loc[model,metric]);err=abs(val-target)
                records.append(dict(model=model,metric=metric,computed=val,archived=target,abs_difference=err,pass_tolerance_1e_10=err<1e-10))
            print(model, 'max error',max(v['abs_difference'] for v in records if v['model']==model),flush=True)
    out=pd.DataFrame(records);out.to_csv(a.output,index=False)
    print(f"{out.pass_tolerance_1e_10.sum()}/{len(out)} comparisons passed tolerance 1e-10")
    if not out.pass_tolerance_1e_10.all(): raise SystemExit(1)

if __name__=='__main__': main()
