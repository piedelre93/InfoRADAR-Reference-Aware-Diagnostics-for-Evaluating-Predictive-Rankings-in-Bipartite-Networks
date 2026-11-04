from pathlib import Path
import io, zipfile, json, sys, time, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mir_radar.io import Dataset
from mir_radar.reference_comparators import colipe_matlab_bias, zietz_analytical_edge_prior, grouped_xswap_independent
p=argparse.ArgumentParser(description='Replay archived independent XSwap and CoLiPE audit comparisons')
p.add_argument('--folds',required=True,help='HMDDV2_FOLDS_RECOVERED.zip')
p.add_argument('--motifmda',required=True,help='MotifMDA-main source ZIP')
p.add_argument('--xswap-ref',required=True,help='Archived independent XSwap 100-chain CSV')
p.add_argument('--colipe-ref',required=True,help='Archived CoLiPE MATLAB-formula bias per-fold CSV')
p.add_argument('--output',required=True,help='Destination folder')
a=p.parse_args()
archive=Path(a.output);archive.mkdir(parents=True,exist_ok=True)
zipf=zipfile.ZipFile(a.folds)
with zipfile.ZipFile(a.motifmda) as mz:
 modelz=zipfile.ZipFile(io.BytesIO(mz.read('MotifMDA-main/experimental results/HMDD.zip')))
 ref100=pd.read_csv(a.xswap_ref)
 ref_colipe=pd.read_csv(a.colipe_ref)
 results=[]; colipe=[]
 model_files={'HiSHANMDA':'HiSHANMDA_balance5fold_SEED_0_FOLD_{}.txt','NIMCGCN':'NIMCGCN_balance5fold_seed_0_fold_{}.txt'}
 models=['HiSHANMDA','NIMCGCN','MINIMDA','SAEMDA','ABMDA']
 for fold in range(1,6):
  start=time.time()
  tr=pd.read_csv(io.BytesIO(zipf.read(f'folds/fold_{fold}/train_original.csv')))
  te=pd.read_csv(io.BytesIO(zipf.read(f'folds/fold_{fold}/test_original.csv')))
  mask=tr.label.to_numpy().astype(bool)
  tr_pos=tr[mask]
  train=np.zeros((495,383),dtype=bool)
  train[tr_pos.miRNA.to_numpy(),tr_pos.disease.to_numpy()]=True
  test=np.zeros(train.shape,dtype=bool)
  pos=te[te.label==1]
  neg=te[te.label==0]
  test[pos.miRNA.to_numpy(),pos.disease.to_numpy()]=True
  bg=np.zeros_like(train)
  bg[neg.miRNA.to_numpy(),neg.disease.to_numpy()]=True
  ds=Dataset(np.zeros(train.shape),np.arange(495).astype(str),np.arange(383).astype(str),train,test,bg,~train,{})
  dq=ds.q_degree;dd=ds.d_degree
  u=te.miRNA.to_numpy();v=te.disease.to_numpy()
  analytical=zietz_analytical_edge_prior(dq[u],dd[v],int(train.sum()))
  arch=ref100[ref100.fold==fold]
  assert np.array_equal(arch[['miRNA','disease','label']].to_numpy(),te[['miRNA','disease','label']].to_numpy())
  formula_abs=float(np.max(np.abs(analytical-arch.Zietz_analytic.to_numpy())))
  out,prior=grouped_xswap_independent(ds,permutations=100,attempts_per_edge=20,
                           seed=20261030,archive_seed_mode=True,fold_number=fold)
  arr=prior[u,v]
  diff=float(np.max(np.abs(arr-arch.XSwap_grouped.to_numpy())))
  auc=roc_auc_score(te.label,arr)
  old_auc=roc_auc_score(te.label,arch.XSwap_grouped)
  results.append({'fold':fold,'pairs':len(te),'n_train':int(train.sum()),'xswap_grouped_max_absolute_error_vs_archived_100':diff,
     'zietz_formula_max_absolute_error_vs_archived_100':formula_abs,'xswap_grouped_auc':float(auc),'archived_auc':float(old_auc),
     'acceptance_rate':out['acceptance_rate'],'elapsed_seconds':round(time.time()-start,1)})
  pa=np.multiply.outer(dq,dd)
  for mi,model in enumerate(models):
   if model in model_files:
    scores=np.loadtxt(io.BytesIO(modelz.read(model_files[model].format(fold))))
    score_test=scores[u,v]
   else:
    frame=pd.read_csv(io.BytesIO(zipf.read(f'folds/fold_{fold}/{model}_original_scores.csv')))
    assert np.array_equal(frame[['miRNA','disease','label']].to_numpy(),te[['miRNA','disease','label']].to_numpy())
    score_test=frame.original_score.to_numpy()
   score_cases=[('original_balanced_test_2172',score_test,pa[u,v])]
   if model in model_files:
    score_cases.append(('all_eligible_nontraining_185241',scores[~train],pa[~train]))
   for universe,ms,ps in score_cases:
    r=colipe_matlab_bias(ms,ps,seed=1000*fold+mi+(100000 if universe.startswith('all_') else 0),tie_repeats=16)
    orig=ref_colipe[(ref_colipe.fold==fold)&(ref_colipe.model==model)&(ref_colipe.universe==universe)].iloc[0]
    colipe.append({'fold':fold,'model':model,'universe':universe,'our_bias':r['bias'],
       'archive_bias':float(orig.colipe_overlap_bias),'abs_diff':abs(r['bias']-orig.colipe_overlap_bias),
       'n_candidates':r['n_candidates']})
  print('fold',fold,'xswap_max_diff',diff,'formula_max_diff',formula_abs,
        'xswap_auc',auc,'colipe_max_diff',max(k['abs_diff'] for k in colipe if k['fold']==fold),flush=True)
 summary={'source':'HMDDv2 original model exports; methodology checked against archived independent audit; not upstream executable parity',
   'xswap_comparison':{'folds':results,'max_prior_difference':float(max(d['xswap_grouped_max_absolute_error_vs_archived_100'] for d in results)),
                       'max_formula_difference':float(max(d['zietz_formula_max_absolute_error_vs_archived_100'] for d in results)),
                       'mean_auc':float(np.mean([d['xswap_grouped_auc'] for d in results]))},
   'colipe_comparison':{'n_cases':len(colipe),'max_abs_bias_error':float(max(d['abs_diff'] for d in colipe)),
                       'mean_abs_bias_error':float(np.mean([d['abs_diff'] for d in colipe]))},
   'critical_distinction':'Neither MATLAB executable CoLiPE nor official hetio/xswap C++ package was executed. The comparison is against published formula/archived independent results.'}
 (archive/'new_toolkit_comparator_parity.json').write_text(json.dumps(summary,indent=2))
 pd.DataFrame(colipe).to_csv(archive/'new_toolkit_colipe_parity_35.csv',index=False)
 pd.DataFrame(results).to_csv(archive/'new_toolkit_xswap_parity_5.csv',index=False)
 print(json.dumps({k:v for k,v in summary.items() if k not in ('xswap_comparison','colipe_comparison')},indent=2))

print('Max XSwap abs difference:',summary['xswap_comparison']['max_prior_difference'])
print('Max CoLiPE abs difference:',summary['colipe_comparison']['max_abs_bias_error'])
