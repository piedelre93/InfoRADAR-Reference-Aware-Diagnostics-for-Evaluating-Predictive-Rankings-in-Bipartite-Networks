import json
from pathlib import Path
import numpy as np
import pytest
from mir_radar.cli import main
from mir_radar.fmap import percentiles
from mir_radar.reproduce import verify_states, synthetic_check


def test_percentiles_unsigned_degree():
    vals=np.array([[0,1,1,4]],dtype=np.uint64)
    expected=np.array([[0,.5,.5,1]])
    assert np.array_equal(percentiles(vals,np.ones_like(vals,bool)),expected)
    # Rank precision is preserved even above the float64 exact integer range.
    a=np.array([[2**63,2**63+1]],dtype=np.uint64)
    assert np.array_equal(percentiles(a,np.ones_like(a,bool)),[[0.,1.]])


def test_verify_states_checks_every_state():
    y=np.eye(2,dtype=bool);allowed=np.ones_like(y);bins=np.zeros(2,dtype=int)
    verify_states(np.array([[0,3],[1,2]]),y,allowed,bins)
    for states,msg in [(np.array([[0,0]]),'Duplicate'),(np.array([[0,1]]),'margin'),(np.array([[0,4]]),'outside')]:
        with pytest.raises(ValueError,match=msg):verify_states(states,y,allowed,bins)
    with pytest.raises(ValueError,match='Ineligible'):verify_states(np.array([[1,2]]),y,y,bins)
    with pytest.raises(ValueError,match='margin'):verify_states(np.array([[1,2]]),y,allowed,np.arange(2))


def test_synthetic_exact_structure_and_cli(tmp_path):
    out=tmp_path/'reproduction';main(['reproduce','synthetic-check','--output',str(out)])
    m=json.loads((out/'run.json').read_text()); assert m['status']=='PASS' and m['comparisons']==9 and not m['new_mcmc']
    with np.load(out/'exact_states.npz') as z:assert z['states'].shape==(484,6,6)
    assert 'not to the complete manuscript' in (out/'report.html').read_text()
    with pytest.raises(SystemExit) as ex:main(['reproduce','synthetic-check','--output',str(out)])
    assert ex.value.code!=0


def test_invalid_archive_no_output(tmp_path):
    bad=tmp_path/'bad.zip';bad.write_bytes(b'wrong input');o=tmp_path/'out'
    with pytest.raises(SystemExit) as e:main(['reproduce','rna','--archive',str(bad),'--output',str(o)])
    assert e.value.code!=0 and not o.exists()


def test_missing_dti_input_no_output(tmp_path):
    companion=tmp_path/'companion.zip';companion.write_bytes(b'not used');out=tmp_path/'out'
    with pytest.raises(SystemExit) as e:main(['reproduce','dti','--archive',str(companion),'--predictions-archive',str(tmp_path/'absent.zip'),'--output',str(out)])
    assert e.value.code!=0 and not out.exists()
