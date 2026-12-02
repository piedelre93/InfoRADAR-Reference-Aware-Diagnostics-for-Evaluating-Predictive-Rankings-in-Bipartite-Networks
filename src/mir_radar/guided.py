"""Small user-facing workflow. The legacy matrix CLI remains available."""
from dataclasses import replace
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
from . import __version__
from .io import load_predictions
from .metrics import retrieval, discriminations
from .diagnostics import pdc, qar, qar_auc, donors_for
from .fmap import fmap


def add_parser(sub):
    x=sub.add_parser('example',help='Create two example CSV input files')
    x.add_argument('--output',default='example')
    for command, help_text in [('check', 'Validate inputs and preview evaluation coverage without running diagnostics'), ('analyze', 'Evaluate predictions from two CSV files; all three diagnostics by default')]:
        x=sub.add_parser(command,help=help_text)
        x.add_argument('--predictions',default='predictions.csv')
        x.add_argument('--known',default='known_associations.csv',help='Complete reference network, including edges outside the score panel')
        x.add_argument('--score-direction',choices=['higher','lower'],default='higher')
        x.add_argument('--k',default='10,20,50',help='Comma-separated candidate budgets')
        x.add_argument('--center-scope',choices=['eligible','all'],default='eligible',help='Eligible ranking candidates (RNA/DTI); all scored cells (HMDD complete-row centering)')
        x.add_argument('--max-dense-gib',type=float,default=4)
        if command=='analyze':
            x.add_argument('--output',default='results')
            x.add_argument('--profile',choices=['quick','thorough','deterministic'],default='quick',help='Quick = exploratory FMAP; thorough = longer MCMC, not guaranteed convergence; deterministic = explicitly skip FMAP')
            x.add_argument('--seed',type=int,default=7)


def _example(dest):
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError('Example directory is not empty; choose a new directory to protect your files')
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    rows=[]; known=[]
    for i in range(8):
        known.append((f'Q{i+1}',f'C{i+1}'))
        for j in range(20):
            if i==j: continue
            rows.append((f'Q{i+1}',f'C{j+1}',round(float(rng.random()),6),int(j==(i+3)%8)))
    pd.DataFrame(rows,columns=['query_id','candidate_id','score','label']).to_csv(dest/'predictions.csv',index=False)
    pd.DataFrame(known,columns=['query_id','candidate_id']).to_csv(dest/'known_associations.csv',index=False)
    print(f'Created {dest}/predictions.csv and {dest}/known_associations.csv')


def input_preview(ds, ks):
    """Cheap coverage checks; never infer or silently change the protocol."""
    positive=ds.test.any(axis=1)
    bg=ds.background if ds.background is not None else np.zeros(ds.test.shape,dtype=bool)
    counts=ds.allowed.sum(axis=1)
    donors=donors_for(ds)
    info=dict(queries=int(len(ds.query_ids)), candidates=int(len(ds.candidate_ids)),
              scored_pairs=int(ds.scored_mask.sum()), eligible_pairs=int(ds.allowed.sum()),
              excluded_known_scored_pairs=int((ds.train & ds.scored_mask).sum()),
              ranking_only_pairs=int((ds.allowed & ~ds.test & ~bg).sum()),
              heldout_positives=int(ds.test.sum()), background_pairs=int(bg.sum()),
              positive_queries=int(positive.sum()), two_class_queries=int((positive & bg.any(axis=1)).sum()),
              potential_qar_queries=len(donors), potential_qar_comparisons=int(sum(map(len,donors.values()))),
              reference_edges_total=int(ds.source['reference_edges_total']),
              reference_edges_outside_panel=int(ds.source['reference_edges_outside_panel']),
              reference_queries_with_zero_degree=int((ds.q_degree==0).sum()),
              reference_candidates_with_zero_degree=int((ds.d_degree==0).sum()),
              min_candidates_positive_queries=int(counts[positive].min()),
              max_candidates_positive_queries=int(counts[positive].max()),
              capped_k_queries={k:int((positive & (counts<=k)).sum()) for k in ks})
    warnings=[]
    if not bg.any(): warnings.append('No label 0 pairs: pooled AUROC, macro AUROC, PDC and QAR-AUC cannot be estimated. Retrieval and QAR@K remain possible.')
    elif not info['two_class_queries']: warnings.append('No query contains both labeled classes: macro AUROC and QAR-AUC cannot be estimated; pooled AUROC can still be calculated.')
    if not donors: warnings.append('No exact-degree matched comparison queries. QAR is not estimable under this reference; matching will not be relaxed automatically.')
    elif len(donors)<info['positive_queries']: warnings.append('Some positive queries lack exact-degree matches. Inspect actual QAR coverage after common-candidate masking.')
    if info['reference_edges_total']==0: warnings.append('The reference graph is empty. All observed degrees are zero. Confirm that this is intentional, not missing training data.')
    elif np.all(ds.d_degree==ds.d_degree[0]): warnings.append('All candidate degrees are identical in the evaluated panel. The candidate-degree reference provides a tied ranking.')
    if not ds.q_degree.any() and info['reference_edges_total']>0: warnings.append('All evaluated queries have zero observed reference degree. Confirm that the query identifiers and reference population are intended.')
    if not ds.d_degree.any() and info['reference_edges_total']>0: warnings.append('All evaluated candidates have zero observed reference degree. Confirm the candidate identifiers and reference population.')
    if (counts[positive]<2).any(): warnings.append('At least one held-out query has fewer than two eligible candidates. FMAP is undefined for the full input under the manuscript percentile definition.')
    for k,n in info['capped_k_queries'].items():
        if n: warnings.append(f'K={k}: {n}/{info["positive_queries"]} positive queries have at most K candidates; top-K includes their entire list. Consider a smaller experimental budget if appropriate.')
    return info,warnings


def preview_lines(info, warnings, args):
    lines=[f"Scored pairs: {info['scored_pairs']}; eligible: {info['eligible_pairs']}; scored known pairs excluded: {info['excluded_known_scored_pairs']}.",
           f"Queries: {info['queries']}; with held-out links: {info['positive_queries']}; with both AUROC classes: {info['two_class_queries']}.",
           f"Held-out links: {info['heldout_positives']}; AUROC background: {info['background_pairs']}; ranking-only pairs: {info['ranking_only_pairs']}.",
           f"Reference links: {info['reference_edges_total']} ({info['reference_edges_outside_panel']} outside the rectangular score-ID panel).",
           f"Potential QAR comparisons before masking: {info['potential_qar_comparisons']} across {info['potential_qar_queries']} queries.",
           f"Score direction: {args.score_direction}; PDC centering scope: {args.center_scope}."]
    lines += ['Warning: '+w for w in warnings]
    return lines


def html_report(lines):
    """Render the deliberately small Markdown report subset without dependencies."""
    body=[]; in_table=False; header=False
    for line in lines:
        if line.startswith('|'):
            if not in_table:
                body.append('<table>'); in_table=True; header=True
            cells=[c.strip() for c in line.strip('|').split('|')]
            if all(c and set(c)<=set('-: ') for c in cells): continue
            tag='th' if header else 'td'; header=False
            body.append('<tr>'+''.join(f'<{tag}>'+escape(c)+f'</{tag}>' for c in cells)+'</tr>')
            continue
        if in_table: body.append('</table>'); in_table=False
        if line.startswith('# '): body.append('<h1>'+escape(line[2:])+'</h1>')
        elif line.startswith('## '): body.append('<h2>'+escape(line[3:])+'</h2>')
        elif line: body.append('<p>'+escape(line)+'</p>')
    if in_table: body.append('</table>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>InfoRADAR evaluation</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#17212b}'
            'h1,h2{line-height:1.2;color:#12344a}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.92rem}'
            'th,td{border-bottom:1px solid #d5dde3;padding:.5rem;text-align:left}th{background:#eef3f6}td:nth-child(n+2){font-variant-numeric:tabular-nums}'
            '</style></head><body>'+''.join(body)+'</body></html>')


def run_guided(a):
    from .cli import _write_json, _write_rows, _sha256
    if a.command=='example': return _example(Path(a.output))
    try: ks=sorted(set(int(k) for k in a.k.split(',')))
    except ValueError: raise ValueError('K values must be comma-separated positive integers, e.g. --k 10,20,50') from None
    if not ks or min(ks)<1: raise ValueError('K values must be positive integers')
    if not np.isfinite(a.max_dense_gib) or a.max_dense_gib<=0: raise ValueError('--max-dense-gib must be finite and positive')
    for f in (a.predictions,a.known):
        if not Path(f).is_file(): raise ValueError(f'Input file not found: {f}. See README or run info-radar example.')
    ds=load_predictions(a.predictions,a.known,a.score_direction,a.max_dense_gib)
    info,warnings=input_preview(ds,ks)
    preview=preview_lines(info,warnings,a)
    print('Input check passed. '+ '\n'.join(preview),flush=True)
    if a.command=='check':
        print('No metrics calculated. Candidate completeness, score direction and reference provenance must be confirmed by the user.')
        return
    if a.seed<0 or a.seed>2**32-1-3*104729: raise ValueError('--seed must be a nonnegative integer within the four-chain seed range')
    dest=Path(a.output)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError('Output directory is not empty; choose a new directory to avoid mixing runs')
    print('Calculating retrieval, discrimination and PDC...',flush=True)
    r,rr=retrieval(ds,ks); d,dr=discriminations(ds)
    baseline=replace(ds,scores=np.broadcast_to(ds.d_degree[None,:],ds.scores.shape).astype(float))
    br,_=retrieval(baseline,ks); bd,_=discriminations(baseline)
    pdx=pdc(ds,degree_scale='raw',center_scope=a.center_scope)
    print('Calculating QAR on exact-degree matched common candidates...',flush=True)
    q={}; qrows=[]
    for k in ks:
        q[k],rows=qar(ds,k=k,seed=a.seed)
        qrows.extend(dict(k=k,**row) for row in rows)
    qa=qar_auc(ds,seed=a.seed)
    settings=dict(burn=15000,draws=100,thin=400,chains=4) if a.profile=='quick' else dict(burn=250000,draws=1100,thin=1600,chains=4)
    if a.profile=='deterministic':
        f,tr={'status':'NOT_RUN','reason':'FMAP explicitly skipped by deterministic profile'},None
    else:
        print(f'Calculating FMAP ({a.profile}; four chains)...',flush=True)
        f,tr=fmap(ds,seed=a.seed,bins='log2',max_cycle=0,raw_traces=True,**settings)
    dest.mkdir(parents=True,exist_ok=True)
    # Stratum-specific manuscript analyses require separate references, not this generic run.
    if 'effects' in f:
        f['effects']={'overall':f['effects']['overall']}
    if tr is not None: np.savez_compressed(dest/'fmap_traces.npz',overall=tr[:,:,0])
    _write_rows(dest/'per_query_retrieval.csv',rr)
    _write_rows(dest/'per_query_auroc.csv',dr)
    _write_rows(dest/'per_query_qar.csv',qrows)
    rows=[]
    def metric(name,value,ref=None,status='OK',meaning='',reason=''):
        if value is None and status!='NOT_RUN': status='NOT_ESTIMABLE'
        rows.append(dict(metric=name,value=value,reference=ref,status=status,interpretation=meaning,reason=reason))
    metric('Pooled AUROC',d.get('sampled_pooled_auroc'),bd.get('sampled_pooled_auroc'),meaning='Global discrimination; reference = candidate degree',reason=d.get('reason',''))
    metric('Macro query AUROC',d.get('within_query_auroc_macro'),bd.get('within_query_auroc_macro'),meaning='Equal query weight; reference = candidate degree',reason='No query has both classes' if not info['two_class_queries'] else '')
    for k in ks:
        metric(f'Recall@{k}',r['metrics'].get(f'recall@{k}'),br['metrics'].get(f'recall@{k}'),meaning='Macro retrieval; reference = candidate degree')
    metric('MRR',r['metrics'].get('reciprocal_rank'),br['metrics'].get('reciprocal_rank'),meaning='Expected reciprocal rank; reference = candidate degree')
    metric('PDC row centering',pdx.get('pdc_model_row_centering'),0,meaning='Centered minus original pooled AUROC on fixed pairs',reason=pdx.get('reason',pdx.get('row_centering_warning','')))
    metric('PDC degree offset',pdx.get('pdc_degree_reference'),0,meaning='AUROC(candidate degree + query degree) minus AUROC(candidate degree)',reason=pdx.get('reason',''))
    for k in ks:
        metric(f'QAR@{k}',q[k].get('qar_ratio'),1,q[k]['status'],'Native/matched hits on common candidates',q[k].get('reason',''))
    metric('QAR-AUC',qa.get('qar_auc_ratio'),1,qa['status'],'Native/matched macro AUROC on common two-class pairs',qa.get('reason',''))
    overall=f.get('effects',{}).get('overall',{})
    quality='EXPLORATORY' if a.profile=='quick' else 'CHECK_CHAINS'
    if f['status']=='NOT_RUN': quality='NOT_RUN'
    if f['status']=='LOW_MOBILITY': warnings.append('FMAP has a zero-move chain: no constrained reference estimate is reported. Inspect feasibility and sampler settings.')
    if f['status']=='OK' and (overall.get('rhat') is None or overall.get('rhat',2)>1.01 or (overall.get('mean_ess_approx') or 0)<400):
        warnings.append('FMAP chain diagnostics are incomplete or below the screening thresholds (R-hat <= 1.01, approximate mean ESS >= 400). Do not use the estimate for publication without further assessment.')
    metric('FMAP',overall.get('fmap_excess'),0,quality,'Observed minus constrained reference mean percentile; inspect chain diagnostics',f.get('reason','No reference estimate: inspect sampler mobility' if f['status']=='LOW_MOBILITY' else ''))
    _write_rows(dest/'metrics.csv',rows)
    result=dict(toolkit={'name':'InfoRADAR (miR-RADAR)','version':__version__},input={**ds.source,'eligible_pairs':int(ds.allowed.sum()),'heldout_positives':int(ds.test.sum()),'background_pairs':int(ds.background.sum()) if ds.background is not None else 0},input_check=info,warnings=warnings,retrieval=r,discrimination=d,degree_reference={'retrieval':br,'discrimination':bd},pdc=pdx,qar=q,qar_auc=qa,fmap=f,metrics=rows,settings=vars(a),provenance={str(p):_sha256(p) for p in (a.predictions,a.known)})
    _write_json(dest/'summary.json',result)
    fmt=lambda v: 'NA' if v is None or not np.isfinite(v) else f'{v:.6f}'
    lines=['# InfoRADAR evaluation','',f'Toolkit version: {__version__}; profile: {a.profile}.','', 'Input: '+str(len(ds.query_ids))+' queries; '+str(int(ds.test.sum()))+' held-out associations; '+str(result['input']['background_pairs'])+' AUROC background pairs.','', '| Metric | Value | Reference | Status |','|---|---:|---:|---|']
    for row in rows: lines.append(f"| {row['metric']} | {fmt(row['value'])} | {fmt(row['reference'])} | {row['status']} |")
    lines+=['','## Input and coverage checks','']+preview_lines(info,warnings,a)
    lines+=['','## How to read the results','', 'PDC: signed change in pooled AUROC under the specified intervention, not an accuracy gain. QAR > 1: original rankings recover more links (or discriminate better for QAR-AUC) than matched alternatives. FMAP > 0: observed links rank higher than the constrained reference; this is not proof of pair-specific biological information.','',f'QAR-AUC eligible queries: {qa.get("recipients",0)}. QAR coverage and native/comparison hits for each K are in summary.json.','',('FMAP was intentionally not run. Rerun with --profile quick or --profile thorough to estimate it.' if f['status']=='NOT_RUN' else f'FMAP sampler status: {f["status"]}; profile: {a.profile}; split rank R-hat: {fmt(overall.get("rhat"))}. Approximate mean ESS: {fmt(overall.get("mean_ess_approx"))}; mean MCSE: {fmt(overall.get("mean_mcse_approx"))}. Even a mobile chain is not proof of adequate mixing. Quick estimates are exploratory. Check traces, acceptance, and repeat with a longer schedule before publication.'),'', 'NA indicates an undefined or unestimated quantity, not zero. Background labels are unannotated comparison pairs, not proven negatives.','', 'This generic run is not an exact replay of all manuscript tables; archived protocols specify distinct masks, ties, sampling and seeds.']
    lines += ['', '## Reference details', '', f"PDC original / centered model AUROC: {fmt(pdx.get('model_pooled_auroc'))} / {fmt(pdx.get('model_row_centered_auroc'))}. Centering scope: {a.center_scope}.", f"PDC candidate degree / candidate plus query degree AUROC: {fmt(pdx.get('degree_prior_auroc'))} / {fmt(pdx.get('degree_plus_query_auroc'))}.", '', '| K | Eligible queries | Matched comparisons | Native hits | Alternative hits |', '|---:|---:|---:|---:|---:|']
    for k in ks: lines.append(f"| {k} | {q[k].get('recipients',0)} | {q[k].get('ordered_donor_pairs',0)} | {fmt(q[k].get('native_hits'))} | {fmt(q[k].get('donor_hits'))} |")
    lines += ['',f"QAR-AUC native / alternative macro AUROC: {fmt(qa.get('native_auroc_mean'))} / {fmt(qa.get('donor_auroc_mean'))}.",f"FMAP observed / reference mean percentile: {fmt(overall.get('observed_mean_percentile'))} / {fmt(overall.get('null_mean_percentile'))}."]
    decomp=pdx.get('original_decomposition') or {}
    if decomp:
        lines += ['',f"Original pooled AUROC: within-query comparison weight {fmt(decomp.get('within_weight'))}; within-query AUROC component {fmt(decomp.get('within_auc'))}; between-query AUROC component {fmt(decomp.get('between_auc'))}. The within-query component is comparison-weighted, not macro query AUROC."]
    if f.get('chains'):
        lines += ['', '| FMAP chain | Accepted proposals | Total proposals | Acceptance fraction |', '|---:|---:|---:|---:|']
        for c in f['chains']: lines.append(f"| {c['chain']+1} | {c['accepted']} | {c['proposals']} | {fmt(c['acceptance'])} |")
    lines+=['','## Metric-specific interpretation','','| Metric | Meaning of reference and contrast | Reason if unavailable |','|---|---|---|']
    for row in rows: lines.append(f"| {row['metric']} | {row['interpretation']} | {row['reason'] or '-'} |")
    lines+=['','## Next steps','', 'Open metrics.csv for the compact numeric table. Use summary.json for exact settings, input hashes, denominators and diagnostic details. Confirm that every intended candidate has a score and the known-association file reflects the intended reference network. This cannot be inferred from CSV validation.']
    (dest/'report.html').write_text(html_report(lines),encoding='utf-8')
    (dest/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:len(rows)+8]));print(f'\nOpen {dest}/report.html in your browser; full details: {dest}/summary.json')
