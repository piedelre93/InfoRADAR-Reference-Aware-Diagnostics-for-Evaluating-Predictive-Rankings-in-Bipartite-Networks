from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from mir_radar.io import load_dataset,read_matrix,Dataset
from mir_radar.metrics import retrieval, tie_hits, tie_ndcg, discriminations
from mir_radar.diagnostics import pdc, qar
from mir_radar.fmap import fmap, check_invariants, bin_ids
from mir_radar.comparators import edge_swap_prior, colipe_inspired
from mir_radar.cli import main


def sample(tmp_path, qn=7, dn=12, npz=False):
    rng=np.random.default_rng(2026)
    q=[f'mirna-{i:02d}' for i in range(qn)]
    d=[f'disease-{i:03d}' for i in range(dn)]
    scores=rng.normal(size=(qn,dn))
    if npz:
        p=tmp_path/'scores.npz'
        np.savez_compressed(p,scores=scores,query_ids=q,candidate_ids=d)
    else:
        p=tmp_path/'scores.csv'
        pd.DataFrame(scores,index=q,columns=d).rename_axis('query_id').to_csv(p)
    train=[(q[i],d[i%dn]) for i in range(qn)]
    test=[(q[i],d[(i+2)%dn]) for i in range(qn)]
    bg=[(q[i],d[(i+3)%dn]) for i in range(qn)]
    for name,arr in [('train',train),('test',test),('background',bg)]:
        pd.DataFrame(arr,columns=['query_id','candidate_id']).to_csv(tmp_path/f'{name}.csv',index=False)
    return dict(scores=str(p),train=str(tmp_path/'train.csv'),test=str(tmp_path/'test.csv'),
                background=str(tmp_path/'background.csv'))


@pytest.mark.parametrize('shape',[(3,5),(7,12),(11,23),(27,9)])
def test_arbitrary_rectangular_shapes(tmp_path,shape):
    ds=load_dataset(**sample(tmp_path,*shape))
    assert ds.scores.shape==shape
    out,rows=retrieval(ds,[1,3,50])
    assert out['status']=='OK' and len(rows)==shape[0]
    assert 0<=out['metrics']['recall@3']<=1
    assert discriminations(ds)[0]['status']=='OK'
    assert pdc(ds)['status']=='OK'


def test_numpy_archive_id_mapping(tmp_path):
    ds=load_dataset(**sample(tmp_path,7,12,npz=True))
    assert ds.scores.shape==(7,12)
    assert 'mirna-00' in ds.query_ids


def test_csv_preserves_zero_padded_ids(tmp_path):
    p=tmp_path/'scores.csv'
    p.write_text('query_id,001,002\n0001,0.8,0.1\n0002,0.2,0.5\n')
    a,q,d=read_matrix(p)
    assert list(q)==['0001','0002'] and list(d)==['001','002']


def test_duplicate_and_unknown_ids_fail(tmp_path):
    files=sample(tmp_path)
    a=pd.read_csv(files['test'])
    a.loc[0,'candidate_id']='a_disease_not_in_matrix'
    a.to_csv(files['test'],index=False)
    with pytest.raises(ValueError,match='unknown candidates'):
        load_dataset(**files)


def test_tie_expectations():
    assert tie_hits(np.array([1.,1.,0.]),np.array([1,0,0],dtype=bool),1)==0.5
    assert abs(tie_ndcg(np.array([1.,1.]),np.array([1,0],dtype=bool),1)-0.5)<1e-12


def test_qar_matched_receiver(tmp_path):
    ds=load_dataset(**sample(tmp_path,7,12))
    q,_=qar(ds,k=3)
    assert q['status']=='OK'
    assert q['recipients']==7
    assert q['ordered_donor_pairs']==7*6
    assert np.isfinite(q['qar_ratio'])


def test_fmap_preserves_all_margins(tmp_path):
    # 2x2 plus alternate positions in a shared degree bin; must be feasible.
    ds=load_dataset(**sample(tmp_path,7,12))
    output,trace=fmap(ds,bins='none',burn=80,draws=12,thin=20,chains=2,
                      seed=9,max_cycle=4,raw_traces=True)
    assert output['n_heldout']==7
    assert trace.shape==(2,12,3)
    assert all(all(k for k in c['conservation'].values()) for c in output['chains'])


def test_edge_swap_prior_margins(tmp_path):
    ds=load_dataset(**sample(tmp_path,7,12))
    out,pri=edge_swap_prior(ds,permutations=4,attempts_per_edge=4,seed=3)
    assert out['status']=='OK' and pri.shape==ds.scores.shape
    assert abs(pri.sum()-ds.train.sum())<1e-9


def test_colipe_adaptation(tmp_path):
    ds=load_dataset(**sample(tmp_path,7,12))
    out=colipe_inspired(ds,ks=(3,),degree_cutoff=1)
    assert out['status']=='OK'
    assert 'algorithm_bias' in out['views']


def test_command_end_to_end(tmp_path):
    d=tmp_path/'d';d.mkdir()
    files=sample(d,7,12)
    argv=['evaluate','--scores',files['scores'],'--train',files['train'],
          '--test',files['test'],'--background',files['background'],
          '--output',str(tmp_path/'results'),'--ks','1,3',
          '--qar-k','3','--colipe-inspired','--xswap','--xswap-permutations','3',
          '--xswap-attempts-per-edge','3','--fmap','--fmap-bins','none',
          '--fmap-burn','80','--fmap-draws','10','--fmap-thin','10',
          '--fmap-chains','2','--fmap-traces']
    main(argv)
    assert (tmp_path/'results'/'summary.json').exists()
    assert (tmp_path/'results'/'fmap_traces.npz').exists()
    import json
    with open(tmp_path/'results'/'summary.json') as f:
        x=json.load(f)
    assert x['input']['matrix_shape']==[7,12]
    assert x['fmap']['status'] in ('OK','LOW_MOBILITY')


def test_sparse_npz_with_sidecars(tmp_path):
    from scipy import sparse
    x=sparse.csr_matrix(np.array([[0.,3.,0.],[4.,0.,5.]]))
    sparse.save_npz(tmp_path/'scores.npz',x)
    pd.DataFrame({'query_id':['0001','0002']}).to_csv(tmp_path/'qs.csv',index=False)
    pd.DataFrame({'candidate_id':['d1','d2','d3']}).to_csv(tmp_path/'ds.csv',index=False)
    a,q,d=read_matrix(tmp_path/'scores.npz',tmp_path/'qs.csv',tmp_path/'ds.csv')
    assert a.shape==(2,3) and a[1,2]==5.
    assert list(q)==['0001','0002']

def test_single_query_valid_shape(tmp_path):
    files=sample(tmp_path,qn=1,dn=6)
    ds=load_dataset(**files)
    assert ds.scores.shape==(1,6)
    assert qar(ds)[0]['status']=='NOT_ESTIMABLE'
    assert retrieval(ds,[1])[0]['status']=='OK'

def test_expected_mrr_with_score_ties(tmp_path):
    files=sample(tmp_path,qn=1,dn=4)
    ds=load_dataset(**files)
    q=0
    elig=np.flatnonzero(ds.allowed[q])
    ds.scores[:]=0.
    # With all three eligible scores tied, first-positive position is uniform 1..3.
    score,rows=retrieval(ds,[1])
    assert abs(rows[0]['reciprocal_rank']-(1+0.5+1/3)/3)<1e-12


def test_common_mask_disease_only_qar_is_unity(tmp_path):
    ds=load_dataset(**sample(tmp_path,qn=7,dn=12))
    ds.scores[:]=np.arange(ds.scores.shape[1],dtype=float)[None,:]
    out,_=qar(ds,k=5)
    assert out['status']=='OK'
    assert abs(out['qar_ratio']-1.0)<1e-12

def test_retrieval_k_above_number_of_candidates(tmp_path):
    ds=load_dataset(**sample(tmp_path,qn=3,dn=5))
    r,_=retrieval(ds,[100])
    assert abs(r['metrics']['recall@100']-1.0)<1e-12
    from mir_radar.metrics import pa_overlap
    p=pa_overlap(ds,[100])
    assert p['overlap']['pa_top100_overlap_fraction']==1.0
