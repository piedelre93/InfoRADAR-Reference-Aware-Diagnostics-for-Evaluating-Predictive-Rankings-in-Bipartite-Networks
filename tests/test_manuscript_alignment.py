import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from mir_radar.io import load_predictions, Dataset
from mir_radar.metrics import safe_auc
from mir_radar.diagnostics import pdc, qar, qar_auc, auc_decomposition
from mir_radar.fmap import fmap, percentiles, setup_edges
from mir_radar.cli import main


def files(tmp_path):
    p=tmp_path/'pred.csv'; k=tmp_path/'known.csv'
    p.write_text('query_id,candidate_id,score,label\n001,A,9,1\n001,B,1,0\n001,C,10,\n002,A,1,0\n002,B,9,1\n002,D,20,\n')
    k.write_text('query_id,candidate_id\nexternal,A\nexternal2,A\n001,elsewhere\n002,elsewhere\n')
    return p,k


def test_long_format_reference_and_masks(tmp_path):
    ds=load_predictions(*files(tmp_path))
    assert ds.query_ids.tolist()==['001','002']
    assert ds.d_degree.tolist()==[2,0,0,0]
    assert ds.q_degree.tolist()==[1,1]
    assert ds.allowed.sum()==6 and ds.background.sum()==2
    assert ds.test.sum()==2 and ds.train.sum()==0
    assert qar(ds,k=1)[0]['qar_ratio'] is None # zero matched hits on common A,B
    assert qar_auc(ds)['donor_auroc_mean']==0
    assert qar_auc(ds)['native_auroc_mean']==1
    p=pdc(ds,center_scope='eligible')
    assert p['degree_scale']=='raw'
    assert p['centered_decomposition']['within_auc']==p['original_decomposition']['within_auc']
    assert percentiles(ds.scores,ds.allowed)[ds.test].mean()==.5


def test_raw_degree_offset_not_legacy():
    shape=(2,2); tr=np.zeros(shape,bool); te=np.eye(2,dtype=bool); bg=~te
    ds=Dataset(np.array([[3.,0.],[1.,2.]]),np.array(['a','b']),np.array(['x','y']),tr,te,bg,~tr,{},np.array([0,5]),np.array([1,4]))
    raw=pdc(ds); legacy=pdc(ds,degree_scale='log1p')
    y=np.array([1,1,0,0]); q=np.array([0,1,0,1]); c=np.array([0,1,1,0])
    assert raw['pdc_degree_reference']==roc_auc_score(y,ds.d_degree[c]+ds.q_degree[q])-roc_auc_score(y,ds.d_degree[c])
    assert legacy['degree_scale']=='log1p'


def test_qar_auc_respects_donor_exclusion():
    tr=np.array([[0,0,0],[1,0,0]],bool)
    te=np.array([[1,1,0],[0,1,0]],bool); bg=np.array([[0,0,1],[0,0,1]],bool)
    ds=Dataset(np.array([[100.,2.,1.],[100.,0.,1.]]),np.array(['a','b']),np.array(['x','y','z']),tr,te,bg,~tr,{},np.array([1,1]))
    o=qar_auc(ds)
    assert o['native_auroc_mean']==.5 and o['donor_auroc_mean']==.5
    assert o['qar_auc_ratio']==1


def test_auc_ties_vs_sklearn():
    rng=np.random.default_rng(42)
    for _ in range(25):
        y=np.r_[np.zeros(25,int),np.ones(25,int)]; s=rng.integers(0,6,50)
        assert abs(safe_auc(y,s)-roc_auc_score(y,s))<1e-14
    assert safe_auc(np.ones(2),np.arange(2)) is None


def test_full_length_support_and_undefined_singletons():
    initial=np.eye(40,dtype=bool)
    assert setup_edges(initial,np.zeros(40,int),cap=0)[4].tolist()==[40]
    ds=Dataset(np.eye(3),np.arange(3),np.arange(3),np.zeros((3,3),bool),np.eye(3,dtype=bool),None,np.eye(3,dtype=bool),{})
    assert fmap(ds)[0]['status']=='NOT_ESTIMABLE'


def test_reject_reference_overlap(tmp_path):
    p,k=files(tmp_path);k.write_text('query_id,candidate_id\n001,A\n')
    with pytest.raises(ValueError,match='overlap'): load_predictions(p,k)


def test_guided_output(tmp_path):
    main(['example','--output',str(tmp_path/'input')]); o=tmp_path/'output'
    main(['analyze','--predictions',str(tmp_path/'input/predictions.csv'),'--known',str(tmp_path/'input/known_associations.csv'),'--output',str(o)])
    j=json.loads((o/'summary.json').read_text()); assert j['pdc']['degree_scale']=='raw'
    assert j['fmap']['settings']['max_cycle']==0
    assert set(j['qar'])=={'10','20','50'}
    assert 'EXPLORATORY' in (o/'report.md').read_text()


def test_fmap_masked_six_cycle_against_exact_reference():
    # Only two feasible networks: identity and a 3-edge alternating cycle.
    # No 2x2 swap can move between them. The exact uniform mean is 0.5.
    te=np.eye(3,dtype=bool); shifted=np.roll(te,1,axis=1); allowed=te|shifted
    ds=Dataset(te.astype(float),np.arange(3),np.arange(3),np.zeros((3,3),bool),te,None,allowed,{})
    o,_=fmap(ds,bins='none',burn=2000,draws=1500,thin=20,chains=4,seed=12,max_cycle=0)
    assert o['status']=='OK'
    assert abs(o['effects']['overall']['null_mean_percentile']-.5)<.025
    assert abs(o['effects']['overall']['fmap_excess']-.5)<.025
    assert all(c['accepted_k2']==0 and c['accepted_k3']>0 for c in o['chains'])
    assert all(all(c['conservation'].values()) for c in o['chains'])
