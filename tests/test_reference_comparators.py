"""Numerical properties of literature equations; no upstream software claims."""
import numpy as np
import pytest
from mir_radar.reference_comparators import (
    colipe_matlab_bias, colipe_matlab_bias_from_orders,
    zietz_analytical_edge_prior, grouped_xswap_independent)
from mir_radar.io import Dataset


def data(mat, scores=None):
    mat=np.asarray(mat,dtype=bool)
    q,d=mat.shape
    empty=np.zeros_like(mat)
    return Dataset(np.zeros((q,d)) if scores is None else scores,
        np.array([str(i) for i in range(q)]),
        np.array([str(i) for i in range(d)]),
        mat,empty,empty,~mat,{})


def test_colipe_identical_order_bias_is_one():
    n=101
    order=np.arange(n,dtype=np.int64)
    assert colipe_matlab_bias_from_orders(order,order)==pytest.approx(1,abs=1e-13)
    x=np.arange(n,dtype=float)
    assert colipe_matlab_bias(x,x,seed=6,tie_repeats=8)['bias']==pytest.approx(1,abs=1e-13)


def test_colipe_ties_deterministic():
    a=np.array([0]*15+[1]*9,dtype=float)
    b=np.arange(24,dtype=float)
    x=colipe_matlab_bias(a,b,seed=17,tie_repeats=16)
    assert x==colipe_matlab_bias(a,b,seed=17,tie_repeats=16)


def test_zietz_formula_known_values():
    u=np.array([1.,3.]);v=np.array([3.,2.])
    x=zietz_analytical_edge_prior(u,v,10)
    expected=u*v/np.sqrt((u*v)**2+(10-u-v+1)**2)
    assert np.allclose(x,expected,rtol=0,atol=1e-14)
    assert float(zietz_analytical_edge_prior(np.array(0),np.array(1),10))==0.


def test_grouped_xswap_rectangular_degree_preservation():
    ds=data([[1,1,0,0,0],[0,1,1,0,0],[0,0,1,1,0],[1,0,0,0,1]])
    report,prior=grouped_xswap_independent(ds,permutations=12,attempts_per_edge=8,seed=7)
    assert report['status']=='OK'
    assert prior.shape==(4,5)
    assert np.allclose(prior.sum(axis=0),ds.d_degree,atol=1e-12)
    assert np.allclose(prior.sum(axis=1),ds.q_degree,atol=1e-12)
    assert np.all((prior>=0)&(prior<=1))


def test_grouped_xswap_period_two_matching():
    ds=data([[1,0],[0,1]])
    report,prior=grouped_xswap_independent(ds,permutations=20,attempts_per_edge=4,seed=5)
    assert report['status']=='OK'
    # Period-2 deterministic chain: alternating odd/even steps prevents trapping.
    assert np.allclose(prior,0.5,atol=1e-12)
