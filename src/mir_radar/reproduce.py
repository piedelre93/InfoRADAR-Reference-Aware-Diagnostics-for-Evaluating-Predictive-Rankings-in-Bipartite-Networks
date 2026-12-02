"""Frozen-score reproduction of explicitly identified manuscript results."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from .io import Dataset, load_predictions
from .metrics import discriminations, retrieval
from .diagnostics import pdc, qar, qar_auc
from .fmap import percentiles, bin_ids

TASKS = {'hmdd-v2': 'Fig. 3A/B (archived pairs only); Tables S3/S27/S28 (selected rows)',
         'hmdd-v32': 'Table 2 full-GIP rows; Tables S5/S11/S12 (selected metrics)',
         'hmdd-v32-fmap': 'Table 2 LambdaRank full-GIP FMAP; primary historical chain regeneration',
         'rna': 'Table 5 / SI S13 Table S50 (primary archived-state replay)',
         'dti-reference': 'Table 4 target-degree baseline and DTI FMAP occupancy constraints (no upstream predictions)',
         'dti': 'Table 4 / SI S12: selected metrics across 27 IDIT blocks (not IC-index)',
         'synthetic-check': 'SI S3: exact 484-state space and formal invariance checks (not the archived 120 worlds)'}

def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def require(ok, msg):
    if not ok: raise ValueError(msg)

def add(rows, model, metric, value, expected, tolerance=1e-10, unit='', mode='frozen_scores'):
    passed = value is not None and np.isfinite(value) and abs(value-expected)<=tolerance
    rows.append(dict(unit=unit,model=model,metric=metric,computed=value,expected=expected,tolerance=tolerance,passed=bool(passed),mode=mode))

def hmdd_v2(path, out):
    rows=[]; fold_rows=[]
    with zipfile.ZipFile(path) as z:
        def nested(name):
            hits=[n for n in z.namelist() if n.endswith('/'+name)]
            require(len(hits)==1, 'Expected one nested '+name)
            return zipfile.ZipFile(io.BytesIO(z.read(hits[0])))
        with nested('HMDDV2_FOLDS_RECOVERED.zip') as f, nested('HMDD_ORIGINAL_PUBLISHED_SCORES.zip') as s:
            for k in range(1,6):
                tr=pd.read_csv(f.open(f'folds/fold_{k}/train_original.csv')); te=pd.read_csv(f.open(f'folds/fold_{k}/test_original.csv'))
                def mask(df,label):
                    a=np.zeros((495,383),bool); d=df[df.label==label]; a[d.miRNA,d.disease]=True; return a
                train,test,bg=mask(tr,1),mask(te,1),mask(te,0)
                require((train.sum(),test.sum(),bg.sum())==(4344,1086,1086),'Unexpected fold counts')
                require(not np.any(train&test) and not np.any(bg&(train|test)),'Overlapping fold masks')
                for name in ('HiSHANMDA','NIMCGCN'):
                    file=next(n for n in s.namelist() if n.startswith(name+'_') and n.lower().endswith(f'fold_{k}.txt'))
                    scores=np.loadtxt(s.open(file)); ds=Dataset(scores,np.arange(495),np.arange(383),train,test,bg,~train,{})
                    p=pdc(ds,center_scope='all'); legacy=pdc(ds,center_scope='all',degree_scale='log1p'); d=p['original_decomposition']
                    fold_rows.append(dict(fold=k,model=name,pooled=p['model_pooled_auroc'],centered=p['model_row_centered_auroc'],degree=p['degree_prior_auroc'],pdc_degree=p['pdc_degree_reference'],pdc_degree_log1p=legacy['pdc_degree_reference'],pdc_center=p['pdc_model_row_centering'],**{f'decomp_{a}':b for a,b in d.items() if isinstance(b,(int,float))}))
    frame=pd.DataFrame(fold_rows); frame.to_csv(out/'fold_metrics.csv',index=False)
    means=frame.groupby('model').mean(numeric_only=True)
    for name,pool,center in [('HiSHANMDA',.9222,.846),('NIMCGCN',.9162,.850)]:
        for metric,target,tol in [('pooled',pool,.000050001),('centered',center,.000500001),('degree',.8538,.000050001)]:
            add(rows,name,metric,means.loc[name,metric],target,tol,unit='five-fold mean')
    # Same reference across both model score sets; do not duplicate the discrepancy.
    add(rows,'degree reference','PDC (raw degree; MS Methods)',means.iloc[0].pdc_degree,.0649,.000050001,unit='five-fold mean')
    add(rows,'degree reference','PDC (log1p degree; alternative scale)',means.iloc[0].pdc_degree_log1p,.0649,.000050001,unit='five-fold mean',mode='scale_diagnostic_not_MS_definition')
    pd.DataFrame([{'scale':'raw','PDC':means.iloc[0].pdc_degree},{'scale':'log1p','PDC':means.iloc[0].pdc_degree_log1p}]).to_csv(out/'pdc_scale_comparison.csv',index=False)
    means.to_csv(out/'mean_metrics.csv'); return rows

def hmdd_v32(path,out):
    rows=[]
    with zipfile.ZipFile(path) as z:
        root=next(n.split('/')[0] for n in z.namelist() if n.endswith('/results/dense_853x591_scores.npy'))+'/'
        shape=(853,591); masks=[]
        for file in ('train_pos.csv','test_pos.csv','test_neg.csv'):
            p=np.loadtxt(io.BytesIO(z.read(root+'source_data/MHMDA-master/train_test/'+file)),delimiter=',').astype(int)
            a=np.zeros(shape,bool);a[p[:,0],p[:,1]]=True;masks.append(a)
        tr,te,bg=masks;require((tr.sum(),te.sum(),bg.sum())==(9957,2489,2489),'Unexpected split counts')
        require(not np.any(tr&te) and not np.any(bg&(tr|te)),'Overlapping split masks')
        for name,file,targets in [('Binary','reference_binary/input/dense_853x591_scores.npy',(.9565,.9232,1.108789517014894,.7275)),('LambdaRank','results/dense_853x591_scores.npy',(.8694,.9226,1.0836240219073632,.7292))]:
            s=np.load(io.BytesIO(z.read(root+file)),allow_pickle=False);ds=Dataset(s,np.arange(853),np.arange(591),tr,te,bg,~tr,{})
            d,_=discriminations(ds);q,_=qar(ds,k=50);r,_=retrieval(ds,[50])
            for metric,v,t,tol in zip(('AUROC','macro_AUROC','QAR50','Recall50','recipients','comparisons'),(d['sampled_pooled_auroc'],d['within_query_auroc_macro'],q['qar_ratio'],r['metrics']['recall@50'],q['recipients'],q['ordered_donor_pairs']),(*targets,503,22471),(.000050001,.000050001,1e-10,.000050001,0,0)):
                add(rows,name,metric,v,t,tol,unit='original split')
    return rows

def verify_states(states, labels, allowed, bins):
    """Check every archived state, not just average occupancy."""
    nr,nc=labels.shape; orig=np.flatnonzero(labels.ravel()); n=len(orig); b=int(bins.max())+1
    require(states.ndim==2 and states.shape[1]==n and len(states)>0 and np.issubdtype(states.dtype,np.integer),'Invalid state array')
    require(np.all((states>=0)&(states<nr*nc)), 'State index outside matrix')
    require(allowed.ravel()[states].all(),'Ineligible state cell')
    require(np.all(np.diff(np.sort(states,axis=1),axis=1)>0),'Duplicate state edge')
    r0=np.bincount(orig//nc,minlength=nr); c0=np.bincount(orig%nc,minlength=nc)
    g0=np.bincount((orig//nc)*b+bins[orig%nc],minlength=nr*b)
    for st in states:
        r,c=st//nc,st%nc
        require(np.array_equal(np.bincount(r,minlength=nr),r0) and np.array_equal(np.bincount(c,minlength=nc),c0) and np.array_equal(np.bincount(r*b+bins[c],minlength=nr*b),g0),'State margin mismatch')

def rna(path,out):
    rows=[]; values=[]
    # ZIP input, no extraction or execution of third-party code needed.
    with zipfile.ZipFile(path) as z:
        r='RNAMIGOS2_CYCLE3/results/'
        s=pd.read_csv(io.BytesIO(z.read(r+'frozen_scores.csv.gz')),compression='gzip',float_precision='round_trip')
        f=pd.read_csv(z.open(r+'observed_native_graph.csv'))
        ref=f.loc[f.structural_partition!='test',['cluster','LIGAND_SMILES']].drop_duplicates().rename(columns={'cluster':'query_id','LIGAND_SMILES':'candidate_id'})
        dref=pd.read_csv(z.open(r+'ligand_reference.csv')).set_index('smiles').development_cluster_observed_degree
        exp=pd.read_csv(z.open('documentation/primary_results.csv')).set_index('model')
        ref.to_csv(out/'reference_edges.csv',index=False)
        states=[]
        for c in range(4):
            with np.load(io.BytesIO(z.read(f'RNAMIGOS2_CYCLE6/results/0_b2_a0_c{c}.npz')),allow_pickle=False) as a:
                require(a['states'].shape==(3000,79),'Unexpected RNA chain schedule'); states.append((a['states'],a['bins']))
        for name in ['aff_0','aff_1','aff_42','rdock','ligand_degree']:
            score=s[name] if name!='ligand_degree' else s.smiles.map(dref)
            pd.DataFrame(dict(query_id=s.pocket_id,candidate_id=s.smiles,score=score,label=s.is_active.astype(int))).to_csv(out/'_predictions.csv',index=False)
            ds=load_predictions(out/'_predictions.csv',out/'reference_edges.csv')
            require((ds.allowed.sum(),ds.test.sum(),len(ds.query_ids))==(49400,79,65),'RNA population mismatch')
            require(np.all(ds.q_degree==0) and np.array_equal(ds.d_degree,dref.reindex(ds.candidate_ids).to_numpy()),'RNA degree mismatch')
            if not values:
                for st,b in states:
                    require(np.array_equal(b,bin_ids(ds.d_degree,'log2')),'RNA bin mismatch');verify_states(st,ds.test,ds.allowed,b)
            p=pdc(ds,center_scope='eligible');d,_=discriminations(ds);rr,_=retrieval(ds,[10,20,50]);pct=percentiles(ds.scores,ds.allowed)
            # State indices use sorted original pocket and SMILES IDs, identical to load_predictions.
            obs=float(pct[ds.test].mean()); null=float(np.mean([pct.ravel()[st].mean(axis=1).mean() for st,b in states]))
            val=dict(pooled_AUROC=d['sampled_pooled_auroc'],macro_AUROC=d['within_query_auroc_macro'],transformed_pooled_AUROC=p['degree_plus_query_auroc'] if name=='ligand_degree' else p['model_row_centered_auroc'],PDC=p['pdc_degree_reference'] if name=='ligand_degree' else p['pdc_model_row_centering'],QAR_AUC=qar_auc(ds)['qar_auc_ratio'],FMAP_observed=obs,FMAP_expected=null,FMAP=obs-null)
            for k in (10,20,50):val[f'Recall{k}']=rr['metrics'][f'recall@{k}'];val[f'QAR{k}']=qar(ds,k=k)[0]['qar_ratio']
            values.append(dict(model=name,**val))
            for key,v in val.items():add(rows,name,key,v,float(exp.loc[name,key]),unit='65 sites',mode='archived_states' if key in ('FMAP_expected','FMAP') else 'frozen_scores')
        f=pd.DataFrame(values).set_index('model');f.loc['aff_mean']=f.loc[['aff_0','aff_1','aff_42']].mean();f.to_csv(out/'primary_metrics.csv')
        for key,v in f.loc['aff_mean'].items():add(rows,'aff_mean',key,v,float(exp.loc['aff_mean',key]),unit='three-seed mean',mode='archived_states' if key in ('FMAP_expected','FMAP') else 'frozen_scores')
        ms={'aff_mean':[.84006,.84258,.00252,.83762,.26154,.39167,.48641,1.50818,1.37672,1.23899,1.02431,.01127],
            'rdock':[.82238,.87439,.05201,.87049,.20000,.28205,.47744,1.79157,1.52491,1.54514,1.11354,.06392],
            'ligand_degree':[.79607,None,0,.87917,.60385,.70769,.73298,1.,1.,1.,1.,.00003]}
        cols=['pooled_AUROC','transformed_pooled_AUROC','PDC','macro_AUROC','Recall10','Recall20','Recall50','QAR10','QAR20','QAR50','QAR_AUC','FMAP']
        for model,targets in ms.items():
            for k,target in zip(cols,targets):
                if target is not None:add(rows,model,k,float(f.loc[model,k]),target,.000005000001,unit='MS Table 5',mode='manuscript_rounded_value')
        (out/'_predictions.csv').unlink(); (out/'reference_edges.csv').unlink()
    return rows

def dti(path,out,predictions):
    """Use independently computed metrics and saved primary occupancies (not new MCMC)."""
    require(predictions is not None and predictions.is_file(), 'Missing upstream predictions ZIP. Obtain it with the companion fetch_inputs.py, then pass --predictions-archive. See docs/PAPER_REPRODUCTION.md.')
    models=['KRLSLRL','KRLSLRG','KRLSKRL','KRLSKRG','kNN','RF','XGBoost','ltr','target_degree']; rows=[]
    with zipfile.ZipFile(path) as release:
        def member(name):
            hits=[n for n in release.namelist() if n.endswith('/'+name) or n==name];require(len(hits)==1,'Missing or ambiguous '+name);return release.read(hits[0])
        manifest=json.loads(member('SOURCE_INPUTS.json'))['IC-index_experiments_predictions.zip']
        require(sha(predictions)==manifest['sha256'],'Upstream predictions SHA-256 mismatch')
        def nested(name):return zipfile.ZipFile(io.BytesIO(member(name)))
        with zipfile.ZipFile(predictions) as z, nested('IC_index_reconstructed_splits.zip') as sp, nested('miR_RADAR_DTI_CYCLE2_PDC.zip') as pz, nested('miR_RADAR_DTI_CYCLE3_QAR.zip') as qz, nested('miR_RADAR_DTI_CYCLE4_FMAP.zip') as fz:
            def table(z,name):return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/'+name) or n==name)))
            keys=['dataset','fold','model']; P=table(pz,'model_pdc.csv').set_index(keys); Q=table(qz,'qar_fold.csv'); Q=Q[Q.protocol=='exact'].set_index(keys+['metric']); F=table(fz,'primary_fmap.csv'); F.model=F.model.replace({'target_degree_control':'target_degree'});F=F.set_index(keys)
            def read(name,dtype=float):return np.loadtxt(z.open('Predictions/'+name+'.csv'),delimiter=',',dtype=dtype)
            for dataset in ('IC','E','GPCR'):
                ix=read('drug_target_index_'+dataset,int); y=read('ground_truth_'+dataset).astype(bool); fold=read('folds_'+dataset,int); masks=np.load(io.BytesIO(sp.read(dataset+'_masks.npz')),allow_pickle=False)['masks']; ss=np.array([read('predictions_'+m+'_IDIT_'+dataset) for m in models[:-1]])
                for f in range(9):
                    sel=fold==f; mask=masks[f,0]; require(np.array_equal(sel,mask==3),'Fold mismatch')
                    d,t=ix[sel].T;ud,di=np.unique(d,return_inverse=True);ut,ti=np.unique(t,return_inverse=True);Y=np.zeros((len(ud),len(ut)),bool);Y[di,ti]=y[sel];require(len(d)==Y.size and len(np.unique(di*len(ut)+ti))==Y.size,'Incomplete IDIT block')
                    tr=ix[(mask==1)&y]; dg=np.bincount(tr[:,0],minlength=ix[:,0].max()+1)[ud];tg=np.bincount(tr[:,1],minlength=ix[:,1].max()+1)[ut]; S=np.empty((9,*Y.shape));S[:8,di,ti]=ss[:,sel];S[8]=tg; bins=bin_ids(tg,'log2'); occ=np.zeros(Y.shape); nd=0
                    for c in range(4):
                        name=next(n for n in fz.namelist() if n.endswith(f'/results/{dataset}_{f}_log2_observed_{c}.npz'))
                        with np.load(io.BytesIO(fz.read(name)),allow_pickle=False) as a:
                            require(np.array_equal(a['Y'],Y) and np.array_equal(a['drugs'],ud) and np.array_equal(a['targets'],ut),'FMAP occupancy IDs or labels mismatch')
                            count=a['occupancy']; n=len(a['trace']);require(n==3000 and np.all(count>=0) and np.all(count<=n),'Invalid occupancy counts')
                            require(np.array_equal(count.sum(0),n*Y.sum(0)) and np.array_equal(count.sum(1),n*Y.sum(1)) and all(np.array_equal(count[:,bins==b].sum(1),n*Y[:,bins==b].sum(1)) for b in np.unique(bins)),'FMAP occupancy margins mismatch');occ+=count;nd+=n
                    occ/=nd
                    for m,s in zip(models,S):
                        ds=Dataset(s,ud,ut,np.zeros_like(Y),Y,~Y,np.ones_like(Y),{},dg,tg); k=(dataset,f,m); unit=f'{dataset} block {f}'; p=pdc(ds,center_scope='eligible'); pct=percentiles(s,ds.allowed)
                        vals={'AUROC':(p['model_pooled_auroc'],P.loc[k,'pooled_auc']),'PDC':(p['pdc_model_row_centering'],P.loc[k,'pdc_center']),'QAR-AUC':(qar_auc(ds,pool='all')['qar_auc_ratio'],Q.loc[k+('QAR-AUC',),'ratio']),'FMAP':(float(((Y-occ)*pct).sum()/Y.sum()),F.loc[k,'delta'])}
                        for K in (10,20,50):
                            qresult, per=qar(ds,k=K,pool='all'); vals[f'QAR@{K}']=(qresult['qar_ratio'],Q.loc[k+(f'QAR@{K}',),'ratio'])
                            if K==10:
                                matched_recall=float(np.mean([v['native_hits_common_mask']/v['retained_positives_common_mask'] for v in per]))
                                vals['matched_Recall@10']=(matched_recall,Q.loc[k+('QAR@10',),'absolute_macro_recall'])
                        for metric,(v,e) in vals.items():add(rows,m,metric,v,e,unit=unit,mode='archived_occupancies' if metric=='FMAP' else 'frozen_scores')
                    print(unit,'calculated',flush=True)
    f=pd.DataFrame(rows);means=f.groupby(['model','metric']).computed.mean().unstack();means.to_csv(out/'block_mean_metrics.csv')
    targets={'KRLSLRL':[.824,-.096,1.,1.,1.,.463,0.], 'KRLSLRG':[.827,-.091,1.,1.,1.,.462,0.],
             'KRLSKRL':[.905,-.017,1.486,2.488,1.402,.751,.229], 'KRLSKRG':[.923,-.011,1.500,2.523,1.416,.772,.243],
             'kNN':[.876,-.006,1.450,2.716,1.426,.685,.208], 'RF':[.907,-.009,1.344,2.246,1.334,.739,.191],
             'XGBoost':[.895,-.030,1.369,2.229,1.261,.703,.202], 'ltr':[.916,-.014,1.512,2.498,1.422,.723,.241],
             'target_degree':[.717,0.,1.,1.,1.,.460,0.]}
    for m,vs in targets.items():
        for k,v in zip(('AUROC','PDC','QAR-AUC','QAR@10','QAR@50','matched_Recall@10','FMAP'),vs):
            add(rows,m,k,float(means.loc[m,k]),v,.000500001,unit='MS Table 4',mode='manuscript_rounded_value')
    return rows

def add_parser(sub):
    p=sub.add_parser('reproduce',help='Recalculate selected manuscript metrics from frozen inputs')
    p.add_argument('benchmark',choices=['list',*TASKS]);p.add_argument('--archive',type=Path,help='Original supplied benchmark ZIP (not extracted)');p.add_argument('--predictions-archive',type=Path,help='DTI upstream score ZIP, SHA-256 checked');p.add_argument('--output',type=Path,help='New result directory (default: reproduction_<benchmark>)')

def run(args):
    import time
    from . import __version__
    started=time.perf_counter()
    name=args.benchmark
    if name=='list':
        for k,v in TASKS.items():print(f'{k}: {v}')
        return
    if name!='synthetic-check' and args.archive is None:
        args.archive=Path(DEFAULT_ARCHIVES[name])
    if name!='synthetic-check':require(args.archive.is_file(),f'Benchmark ZIP not found: {args.archive}. Put it in this directory or pass --archive. See docs/PAPER_REPRODUCTION.md.')
    if name=='dti':
        args.predictions_archive=args.predictions_archive or Path('IC-index_experiments_predictions.zip')
        require(args.predictions_archive.is_file(),'DTI needs the upstream predictions ZIP from https://doi.org/10.5281/zenodo.18140023; see docs/PAPER_REPRODUCTION.md.')
        require(sha(args.predictions_archive)=='19b4799c3eae36fc72be9548d227c3db5ba74643aac6f10ccc7fc64511132c36','Upstream predictions SHA-256 mismatch')
    out=args.output or Path('reproduction_'+name)
    meta={'benchmark':name,'scope':TASKS[name],'archive_sha256':sha(args.archive) if args.archive else None,'status':'RUNNING','new_mcmc':name=='hmdd-v32-fmap','toolkit_version':__version__,'archive_filename':args.archive.name if args.archive else None}
    if name!='synthetic-check':require(meta['archive_sha256'] in {ARCHIVE_SHA[name], *([HMDD_PACK_SHA] if name.startswith('hmdd-') else [])},'Benchmark ZIP differs from the verified release; obtain the exact named archive.')
    if args.predictions_archive:meta['predictions_sha256']=sha(args.predictions_archive)
    out.mkdir(parents=True,exist_ok=False)
    def save(): (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    try:
        rows=dti(args.archive,out,args.predictions_archive) if name=='dti' else {'hmdd-v2':hmdd_v2,'hmdd-v32':hmdd_v32,'rna':rna,'dti-reference':dti_reference,'synthetic-check':synthetic_check,'hmdd-v32-fmap':hmdd_v32_fmap}[name](args.archive,out)
        f=pd.DataFrame(rows);f.to_csv(out/'comparison.csv',index=False)
        meta.update(status='PASS' if f.passed.all() else 'FAIL',comparisons=len(f),passed=int(f.passed.sum()),elapsed_seconds=round(time.perf_counter()-started,3))
        (out/'README.txt').write_text(f"{name}: {meta['passed']}/{meta['comparisons']} numerical comparisons passed.\nScope: {TASKS[name]}\nOpen comparison.csv for computed and reference values, tolerance and pass/fail.\nSee the mode column for frozen-score, archived-state, or regenerated-reference comparisons.\nThis is not a full paper reproduction.\n")
        save(); write_html(out,meta,f); print((out/'README.txt').read_text());require(meta['status']=='PASS','One or more numerical comparisons failed; inspect comparison.csv')
    except Exception as e:
        meta.update(status='FAIL',error=str(e),elapsed_seconds=round(time.perf_counter()-started,3));save();raise

ARCHIVE_SHA={'hmdd-v2':'e93819bd51d9647d0649ba508c8642903cd6ed796ebd17f0fca06665d53d1c6d',
             'hmdd-v32':'3ac138847d1ecd626c748061d47de73849d8000ca2a83400a2e56bce375220b0',
             'rna':'d5987e6697b370e11f00e60aee5cbafd9baeae603928137a908ff890fedbae13',
             'dti':'7b617e1432ef0632e3288e023eb8dea1e978fac8ae809843a7bb4f2493b9c17f'}
ARCHIVE_SHA['hmdd-v32-fmap']=ARCHIVE_SHA['hmdd-v32']
ARCHIVE_SHA['dti-reference']=ARCHIVE_SHA['dti']
HMDD_PACK_SHA='2af9b6b615504ec0e502d21c3a33f20f2027249b279754dc7474bbff3ed039de'
DEFAULT_ARCHIVES={**{k:'InfoRADAR_HMDD_frozen_inputs_rc3.zip' for k in ('hmdd-v2','hmdd-v32','hmdd-v32-fmap')},'rna':'miR_RADAR_RNAmigos2_Zenodo_v1.1.zip','dti':'miR_RADAR_DTI_ZENODO_v1.0.0_FINAL.zip','dti-reference':'miR_RADAR_DTI_ZENODO_v1.0.0_FINAL.zip'}

def hmdd_v32_fmap(path,out):
    from .fmap import setup_edges, check_invariants
    from .fmap_cycles import cycle_sampler
    rows=[]; chains=[]; got=[]
    with zipfile.ZipFile(path) as z:
        root=next(n.split('/')[0] for n in z.namelist() if n.endswith('/results/dense_853x591_scores.npy'))+'/'
        s=np.load(io.BytesIO(z.read(root+'results/dense_853x591_scores.npy')),allow_pickle=False); tr=np.zeros(s.shape,np.uint8); te=tr.copy()
        for a,name in ((tr,'train_pos.csv'),(te,'test_pos.csv')):
            pairs=np.loadtxt(io.BytesIO(z.read(root+'source_data/MHMDA-master/train_test/'+name)),delimiter=',').astype(int);a[pairs[:,0],pairs[:,1]]=1
        require((tr.sum(),te.sum())==(9957,2489) and not np.any(tr&te),'Mask mismatch')
        allowed=1-tr;deg=tr.sum(0);bins=bin_ids(deg,'log2'); edge=setup_edges(te,bins,cap=16)
        pct=np.stack([percentiles(s,allowed>0),percentiles(np.broadcast_to(deg,s.shape),allowed>0)]);obs=(pct*te).sum(axis=(1,2))/te.sum()
        with np.load(io.BytesIO(z.read(root+'results/FMAP_TRACE_log2_all.npz')),allow_pickle=False) as a: expected=a['traces']; archived_obs=a['observed']
        require(expected.shape==(4,1100,2),'Historical chain count mismatch')
        for c in range(4):
            seed=20261030+2*1031+c*37619+1199
            trace,acc,prop,end,_,_=cycle_sampler(te,allowed,pct,*edge,seed,250000,1100,1600,0)
            inv=check_invariants(te>0,end>0,allowed>0,bins);require(all(inv.values()),'FMAP end state violates constraints')
            err=float(np.max(np.abs(trace-expected[c])));got.append(trace)
            chains.append(dict(chain=c,seed=seed,retained=len(trace),max_absolute_error=err,exact_float_values=bool(np.array_equal(trace,expected[c])),accepted=int(acc.sum()),**inv))
            add(rows,'LambdaRank and degree prior','maximum scalar trace error',err,0.,1e-10,unit=f'chain {c}',mode='regenerated_historical_reference')
            print('Historical FMAP chain',c,'max error',err,flush=True)
        got=np.stack(got)
        for i,model in enumerate(('LambdaRank','degree prior')):
            for key,v,e in [('observed',obs[i],archived_obs[i]),('expected',got[:,:,i].mean(),expected[:,:,i].mean()),('FMAP',obs[i]-got[:,:,i].mean(),archived_obs[i]-expected[:,:,i].mean())]:
                add(rows,model,key,float(v),float(e),mode='regenerated_historical_reference')
        add(rows,'LambdaRank','FMAP (MS Table 2)',float(obs[0]-got[:,:,0].mean()),.01257,.000005000001,mode='manuscript_rounded_value')
        np.savez_compressed(out/'regenerated_traces.npz',traces=got,observed=obs);pd.DataFrame(chains).to_csv(out/'chains.csv',index=False)
    return rows

def synthetic_check(path,out):
    """Exact structural cross-check of SI S3, not a reconstruction of its random worlds."""
    from itertools import combinations, product
    from .metrics import safe_auc
    row_groups=np.array([[1,0],[1,1],[1,1],[2,1],[1,2],[0,1]])
    def enumerate_group(r):
        states=[]
        for choices in product(*(list(combinations(range(3),int(k))) for k in r)):
            a=np.zeros((6,3),bool)
            for i,cols in enumerate(choices):a[i,list(cols)]=True
            if np.array_equal(a.sum(0),[1,2,3]):states.append(a)
        return states
    a,b=enumerate_group(row_groups[:,0]),enumerate_group(row_groups[:,1]);states=np.array([np.hstack([x,y]) for x,y in product(a,b)]);occ=states.mean(0);rows=[]
    for key,v,e in [('group A states',len(a),22),('group B states',len(b),22),('joint states',len(states),484)]:add(rows,'enumeration',key,v,e,0,mode='exact_enumeration')
    labels=states[0];allowed=np.ones((6,6),bool);degree=np.broadcast_to(np.array([1,2,3,1,2,3],float),(6,6));offset=3*np.log1p(row_groups.sum(1))[:,None]
    for model,s in [('candidate-only',degree),('candidate-only plus query offset',degree+offset),('all ties',np.zeros((6,6)))]:
        ds=Dataset(s,np.arange(6),np.arange(6),np.zeros((6,6),bool),labels,~labels,allowed,{},np.ones(6,int))
        pct=percentiles(s,allowed);q=qar(ds,k=2,pool='all')[0];v=float(((labels-occ)*pct).sum()/labels.sum())
        add(rows,model,'FMAP',v,0.,mode='formal_invariance_check');add(rows,model,'QAR@2',q['qar_ratio'],1.,mode='formal_invariance_check')
    # Direct additive offset test on exactly the same labeled pairs.
    base=safe_auc(labels.ravel(),degree.ravel());shifted=safe_auc(labels.ravel(),(degree+offset).ravel());pd.DataFrame([dict(original_AUROC=base,shifted_AUROC=shifted,PDC=shifted-base)]).to_csv(out/'offset_example.csv',index=False)
    np.savez_compressed(out/'exact_states.npz',states=states,inclusion_probabilities=occ)
    return rows

def dti_reference(path,out):
    """Independent constraint checks and target-degree replay from saved labels/degrees.
    Occupancy counts can check aggregate constraints, not every retained binary state.
    """
    from .metrics import safe_auc
    rows=[]; constraints=[]; block=[]
    with zipfile.ZipFile(path) as release:
        def nested(name):return zipfile.ZipFile(io.BytesIO(release.read(next(n for n in release.namelist() if n.endswith('/'+name)))))
        with nested('miR_RADAR_DTI_CYCLE4_FMAP.zip') as fz,nested('miR_RADAR_DTI_CYCLE2_PDC.zip') as pz:
            F=pd.read_csv(fz.open(next(n for n in fz.namelist() if n.endswith('/primary_fmap.csv'))));F=F[F.model=='target_degree_control'].set_index(['dataset','fold']);P=pd.read_csv(pz.open('results/fold_pdc.csv')).set_index(['dataset','fold'])
            for dataset in ('IC','E','GPCR'):
                for f in range(9):
                    unit=f'{dataset} block {f}';reference=None;occ=None; nd=0
                    for base,variant in [(2,'observed'),(2,'alternative'),(4,'observed')]:
                        for c in range(4):
                            tag=f'{dataset}_{f}_log{base}_{variant}_{c}.npz';member=next(n for n in fz.namelist() if n.endswith('/'+tag))
                            with np.load(io.BytesIO(fz.read(member)),allow_pickle=False) as a:
                                Y=a['Y'].astype(bool);tg=a['training_target_degree'];bins=bin_ids(tg,'log'+str(base));count=a['occupancy'];n=len(a['trace']);ids=(a['drugs'],a['targets'])
                                require(np.array_equal(a['Y'],Y) and np.array_equal(a['bins'],bins),'DTI binary labels or bins mismatch')
                                if reference is None:reference=(Y.copy(),tg.copy(),ids[0].copy(),ids[1].copy());occ=np.zeros(Y.shape)
                                require(all(np.array_equal(x,y) for x,y in zip(reference,(Y,tg,*ids))),'DTI chain population mismatch')
                                ok=(n==3000 and count.shape==Y.shape and np.issubdtype(count.dtype,np.integer) and np.all(count>=0) and np.all(count<=n) and np.array_equal(count.sum(0),n*Y.sum(0)) and np.array_equal(count.sum(1),n*Y.sum(1)) and all(np.array_equal(count[:,bins==b].sum(1),n*Y[:,bins==b].sum(1)) for b in np.unique(bins)))
                                require(ok,'DTI occupancy margin failure: '+tag)
                                for key in ('initial','end'):
                                    state=a[key];require(np.array_equal(state,state.astype(bool)) and np.array_equal(state.sum(0),Y.sum(0)) and np.array_equal(state.sum(1),Y.sum(1)) and all(np.array_equal(state[:,bins==b].sum(1),Y[:,bins==b].sum(1)) for b in np.unique(bins)),f'DTI {key} margin mismatch: {tag}')
                                constraints.append(dict(dataset=dataset,fold=f,base=base,variant=variant,chain=c,draws=n,aggregate_and_endpoint_constraints=True))
                                if base==2 and variant=='observed':occ+=count;nd+=n
                    Y,tg,*_=reference;score=np.broadcast_to(tg,Y.shape).astype(float);pct=percentiles(score,np.ones_like(Y));obs=float(pct[Y].mean());null=float((pct*occ/nd).sum()/Y.sum());auc=safe_auc(Y.ravel(),score.ravel());key=(dataset,f)
                    for metric,v,e in [('AUROC',auc,P.loc[key,'target_degree_auc']),('FMAP_observed',obs,F.loc[key,'observed']),('FMAP_expected',null,F.loc[key,'null_mean']),('FMAP',obs-null,F.loc[key,'delta'])]:add(rows,'target degree',metric,v,e,unit=unit,mode='archived_occupancies' if metric.startswith('FMAP') else 'archived_labels_and_degree')
                    block.append(dict(dataset=dataset,fold=f,AUROC=auc,FMAP=obs-null))
    df=pd.DataFrame(block);df.to_csv(out/'block_metrics.csv',index=False);pd.DataFrame(constraints).to_csv(out/'occupancy_constraints.csv',index=False)
    add(rows,'target degree','AUROC (MS Table 4)',df.AUROC.mean(),.717,.000500001,unit='27-block mean',mode='manuscript_rounded_value')
    add(rows,'target degree','FMAP (MS Table 4)',df.FMAP.mean(),0.,.000500001,unit='27-block mean',mode='manuscript_rounded_value')
    return rows

def write_html(out,meta,frame):
    from html import escape
    from . import __version__
    f=frame.sort_values('passed',kind='stable').copy();f['passed']=f.passed.map({True:'PASS',False:'FAIL'})
    table=f.to_html(index=False,escape=True,float_format=lambda x:f'{x:.10g}',border=0)
    status=escape(meta['status']); scope=escape(meta['scope']); name=escape(meta['benchmark'])
    message='All selected checks passed.' if status=='PASS' else 'One or more selected comparisons differ. Inspect the failed rows; do not treat this as successful reproduction.'
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>InfoRADAR reproduction: {name}</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#222}}h1{{line-height:1.15}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:.5rem;text-align:left}}th{{background:#eee}}.status{{font-weight:700;color:{'#186642' if status=='PASS' else '#a13720'}}}code{{overflow-wrap:anywhere}}.note{{color:#555}}.scroll{{overflow-x:auto}}</style><h1>InfoRADAR paper reproduction — {name}</h1><p class="status">{status}: {meta['passed']}/{meta['comparisons']} selected numerical comparisons</p><p>{message}</p><p><strong>Scope:</strong> {scope}</p><p class="note">A pass applies only to the listed checks, not to the complete manuscript. Archived states/occupancies and newly generated chains are distinct. See the mode column. Toolkit {escape(__version__)}.</p><p>Input SHA-256: <code>{escape(str(meta.get('archive_sha256')))}</code></p><p><a href="comparison.csv">Download numerical comparisons (CSV)</a> · <a href="run.json">Run metadata (JSON)</a></p><div class="scroll">{table}</div></html>'''
    (out/'report.html').write_text(html,encoding='utf-8')
