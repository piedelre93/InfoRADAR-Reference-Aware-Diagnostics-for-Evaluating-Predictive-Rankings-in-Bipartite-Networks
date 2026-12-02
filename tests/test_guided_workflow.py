import csv
import json
from pathlib import Path
import pytest
from mir_radar.cli import main
from mir_radar.io import load_predictions


def demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(['example','--output','inputs'])
    for p in Path('inputs').iterdir(): p.rename(p.name)


def test_default_names_and_preflight(tmp_path, monkeypatch, capsys):
    demo(tmp_path,monkeypatch)
    main(['check'])
    out=capsys.readouterr().out
    assert 'Input check passed' in out and 'Potential QAR comparisons before masking: 56' in out
    assert 'K=50' in out and 'No metrics calculated' in out
    assert not Path('results').exists()


def test_default_analysis_and_browser_report(tmp_path,monkeypatch):
    demo(tmp_path,monkeypatch)
    main(['analyze','--profile','deterministic'])
    j=json.loads(Path('results/summary.json').read_text())
    assert j['fmap']['status']=='NOT_RUN'
    assert j['input_check']['heldout_positives']==8
    assert j['pdc']['degree_scale']=='raw'
    rows={r['metric']:r for r in csv.DictReader(Path('results/metrics.csv').open())}
    assert rows['FMAP']['status']=='NOT_RUN' and not rows['FMAP']['value']
    assert float(rows['QAR@10']['value'])==pytest.approx(1.3125)
    assert 'FMAP was intentionally not run' in Path('results/report.html').read_text()
    assert 'within-query comparison weight' in Path('results/report.html').read_text()
    assert not Path('results/fmap_traces.npz').exists()
    old=Path('results/summary.json').read_bytes()
    with pytest.raises(SystemExit) as exc: main(['analyze','--profile','deterministic'])
    assert exc.value.code==2 and Path('results/summary.json').read_bytes()==old


def test_no_background_and_no_matches(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('predictions.csv').write_text('query_id,candidate_id,score,label\nq1,a,2,1\nq1,b,1,\nq2,a,1,\nq2,b,2,1\n')
    Path('known_associations.csv').write_text('query_id,candidate_id\nq1,c\nq2,d\nq2,e\n')
    main(['analyze','--profile','deterministic','--k','1'])
    j=json.loads(Path('results/summary.json').read_text())
    assert j['pdc']['status']=='NOT_ESTIMABLE'
    assert j['qar']['1']['status']=='NOT_ESTIMABLE'
    assert j['retrieval']['metrics']['recall@1']==1
    assert any('No label 0' in w for w in j['warnings'])
    assert any('No exact-degree' in w for w in j['warnings'])
    assert 'No recipients have matched donors' in Path('results/report.html').read_text()


def test_malformed_csv_fails_before_analysis(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path)
    Path('predictions.csv').write_text('query_id,candidate_id,score,label\nq,a,2,1,unexpected\n')
    Path('known_associations.csv').write_text('query_id,candidate_id\n')
    with pytest.raises(SystemExit): main(['check'])
    assert 'expected 4' in capsys.readouterr().err
    assert not Path('results').exists()


def test_missing_files_and_bad_options(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit): main(['check'])
    assert 'Input file not found' in capsys.readouterr().err
    with pytest.raises(SystemExit): main(['check','--k','a'])
    assert 'comma-separated positive integers' in capsys.readouterr().err
    with pytest.raises(SystemExit): main(['check','--max-dense-gib','nan'])
    assert 'finite and positive' in capsys.readouterr().err


def test_example_protects_existing_files(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(['example'])
    p=Path('example/predictions.csv'); original=p.read_bytes()
    with pytest.raises(SystemExit): main(['example'])
    assert p.read_bytes()==original


def test_orientation_is_explicit(tmp_path,monkeypatch):
    demo(tmp_path,monkeypatch)
    higher=load_predictions('predictions.csv','known_associations.csv')
    lower=load_predictions('predictions.csv','known_associations.csv','lower')
    assert (higher.scores==-lower.scores).all()
    assert (higher.allowed==lower.allowed).all()
