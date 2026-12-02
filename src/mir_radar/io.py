"""Validated input contract for any rectangular query x candidate scores."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

@dataclass
class Dataset:
    scores: np.ndarray
    query_ids: np.ndarray
    candidate_ids: np.ndarray
    train: np.ndarray
    test: np.ndarray
    background: np.ndarray | None
    allowed: np.ndarray
    source: dict

    query_degree_override: np.ndarray | None = None
    candidate_degree_override: np.ndarray | None = None
    scored_mask: np.ndarray | None = None

    @property
    def q_degree(self):
        return self.query_degree_override if self.query_degree_override is not None else self.train.sum(axis=1).astype(int)

    @property
    def d_degree(self):
        return self.candidate_degree_override if self.candidate_degree_override is not None else self.train.sum(axis=0).astype(int)


def _read_ids(path):
    # Treat every identifier as an opaque string; preserve leading zeros.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.shape[1] != 1:
        raise ValueError('ID sidecars must have exactly one column, including header')
    return frame.iloc[:, 0].to_numpy(dtype=str)


def read_matrix(path, query_ids=None, candidate_ids=None, max_dense_gib=4.0):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.npy':
        a = np.load(path, allow_pickle=False)
        if query_ids is None or candidate_ids is None:
            raise ValueError('For .npy scores, supply --query-ids and --candidate-ids CSV sidecars')
        q, d = _read_ids(query_ids), _read_ids(candidate_ids)
    elif suffix == '.npz':
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if {'scores', 'query_ids', 'candidate_ids'} <= keys:
                a, q, d = z['scores'], z['query_ids'].astype(str), z['candidate_ids'].astype(str)
            elif {'data', 'indices', 'indptr', 'shape', 'format'} <= keys:
                if query_ids is None or candidate_ids is None:
                    raise ValueError('SciPy sparse .npz requires --query-ids and --candidate-ids')
                # Sparse score matrices are loaded into a dense array; dense memory guard applies.
                sp = sparse.load_npz(path)
                if np.prod(sp.shape) * 8 > max_dense_gib * (1024**3):
                    raise MemoryError('Sparse score matrix would exceed --max-dense-gib when densified')
                a = sp.toarray()
                q, d = _read_ids(query_ids), _read_ids(candidate_ids)
            else:
                raise ValueError('.npz must store scores/query_ids/candidate_ids or SciPy sparse data')
    elif suffix in ('.csv', '.tsv'):
        import csv
        with path.open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f, delimiter="," if suffix == ".csv" else "\t"))
        if len(set(header)) != len(header):
            raise ValueError("Duplicate score table header")
        frame = pd.read_csv(path, sep=',' if suffix == '.csv' else '\t', dtype=str, keep_default_na=False)
        if frame.shape[1] < 2:
            raise ValueError('Wide score table requires one identifier column and >=1 score column')
        q = frame.iloc[:, 0].to_numpy(dtype=str)
        d = np.asarray(frame.columns[1:], dtype=str)
        a = frame.iloc[:, 1:].to_numpy(dtype=float)
    else:
        raise ValueError('Scores: wide .csv/.tsv, .npz or .npy (plus ID sidecars)')
    if not hasattr(a, 'ndim') or a.ndim != 2:
        raise ValueError('Input scores must be a two-dimensional matrix')
    if np.prod(a.shape) * 8 > max_dense_gib * (1024**3):
        raise MemoryError('Scores would exceed --max-dense-gib when materialized')
    a = np.asarray(a, dtype=np.float64)
    q, d = np.asarray(q, dtype=str), np.asarray(d, dtype=str)
    if a.shape != (len(q), len(d)):
        raise ValueError(f'Score shape {a.shape} does not match IDs {(len(q), len(d))}')
    if a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError('Need at least one query and one candidate')
    if not np.isfinite(a).all():
        raise ValueError('Scores must be finite (no NaN or infinity)')
    if len(set(q)) != len(q) or len(set(d)) != len(d):
        raise ValueError('Duplicate query IDs or candidate IDs')
    if any(not x.strip() for x in q) or any(not x.strip() for x in d):
        raise ValueError('Empty query or candidate identifiers')
    return a, q, d


def read_edges(path, q_index, d_index, shape, name):
    out = np.zeros(shape, dtype=bool)
    if path is None:
        return out
    delim = '\t' if str(path).lower().endswith('.tsv') else ','
    frame = pd.read_csv(path, sep=delim, dtype=str, keep_default_na=False)
    # Prefer unambiguous names, with common biological aliases accepted.
    qc = next((x for x in ('query_id', 'mirna', 'miRNA') if x in frame.columns), None)
    dc = next((x for x in ('candidate_id', 'disease_id', 'disease') if x in frame.columns), None)
    if qc is None or dc is None:
        raise ValueError(f'{name}: use query_id,candidate_id (aliases: mirna,disease_id)')
    if frame.duplicated([qc, dc]).any():
        raise ValueError(f'{name}: duplicate edges')
    uq = set(frame[qc]) - set(q_index)
    ud = set(frame[dc]) - set(d_index)
    if uq or ud:
        raise ValueError(f'{name}: {len(uq)} unknown queries; {len(ud)} unknown candidates')
    if len(frame):
        qr = np.fromiter((q_index[x] for x in frame[qc]), dtype=int, count=len(frame))
        dr = np.fromiter((d_index[x] for x in frame[dc]), dtype=int, count=len(frame))
        out[qr, dr] = True
    return out


def load_dataset(scores, train, test, background=None, eligibility=None, query_ids=None,
                 candidate_ids=None, max_dense_gib=4.0):
    a, q, d = read_matrix(scores, query_ids=query_ids, candidate_ids=candidate_ids,
                          max_dense_gib=max_dense_gib)
    qi = {x:i for i,x in enumerate(q)}
    di = {x:i for i,x in enumerate(d)}
    tr = read_edges(train, qi, di, a.shape, 'Train')
    te = read_edges(test, qi, di, a.shape, 'Test')
    bg = read_edges(background, qi, di, a.shape, 'Background') if background else None
    if (tr & te).any():
        raise ValueError('Train and test positives overlap')
    if bg is not None and (bg & (tr | te)).any():
        raise ValueError('Background overlaps a train or test positive')
    if te.sum() == 0:
        raise ValueError("Test must contain at least one association")
    allowed = ~tr
    if eligibility:
        elig = read_edges(eligibility, qi, di, a.shape, 'Eligibility')
        allowed &= elig
        if (te & ~allowed).any():
            raise ValueError('Test positives must be within the eligible candidate mask')
        if bg is not None and (bg & ~allowed).any():
            raise ValueError('Background pairs must be within the eligible candidate mask')
    return Dataset(a,q,d,tr,te,bg,allowed,{
        'scores':str(scores),'train':str(train),'test':str(test),
        'background':str(background) if background else None,
        'eligibility':str(eligibility) if eligibility else None,
        'matrix_shape':[int(a.shape[0]),int(a.shape[1])],
        'matrix_cells':int(a.size),
    })


def load_predictions(predictions, known, score_direction='higher', max_dense_gib=4.0):
    """Long-form eligible scores, plus complete reference-network edges.

    Absent pairs are unscored/ineligible, not zero scores. Blank labels rank
    but do not enter discrimination. Reference edges outside the score panel
    contribute to degrees, as in rectangular DTI and RNA screening.
    """
    def read(path, cols):
        import csv
        with open(path, encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            try:
                header = next(reader, [])
                for row in reader:
                    if row and len(row)!=len(header):
                        raise ValueError(f'{path}: CSV row ending at line {reader.line_num} has {len(row)} fields, expected {len(header)}')
            except csv.Error as exc:
                raise ValueError(f'{path}: malformed CSV near line {reader.line_num}: {exc}') from exc
        if len(set(header)) != len(header): raise ValueError(f'{path}: duplicate column names')
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = set(cols) - set(frame.columns)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        frame = frame[list(cols)]
        for c in ('query_id', 'candidate_id'):
            if frame[c].str.strip().eq('').any():
                raise ValueError(f'{path}: empty {c}')
        if frame.duplicated(['query_id', 'candidate_id']).any():
            raise ValueError(f'{path}: duplicate query/candidate pairs')
        return frame
    p = read(predictions, ('query_id','candidate_id','score','label'))
    ref = read(known, ('query_id','candidate_id'))
    if p.empty:
        raise ValueError('predictions.csv is empty')
    if not p.label.isin(['0','1','']).all():
        raise ValueError('label must be 1 (held-out association), 0 (AUROC background), or blank (ranking only)')
    try:
        vals = np.array([float(v) for v in p.score], dtype=float)
    except (ValueError,TypeError) as exc:
        raise ValueError(f'{predictions}: score must be a finite number in every row ({exc})') from exc
    if not np.isfinite(vals).all():
        raise ValueError('All prediction scores must be finite')
    if score_direction not in ('higher','lower'):
        raise ValueError('score_direction must be higher or lower')
    if score_direction == 'lower': vals = -vals
    q = np.array(sorted(p.query_id.unique()), dtype=str)
    d = np.array(sorted(p.candidate_id.unique()), dtype=str)
    shape = (len(q), len(d))
    # Conservative guard for simultaneous dense intermediate arrays.
    if shape[0]*shape[1]*64 > max_dense_gib * 1024**3:
        raise MemoryError('Dense evaluation exceeds memory guard; evaluate one independent split/block at a time')
    qi = {v:i for i,v in enumerate(q)}; di = {v:i for i,v in enumerate(d)}
    qr = p.query_id.map(qi).to_numpy(int); dc = p.candidate_id.map(di).to_numpy(int)
    a = np.zeros(shape); present = np.zeros(shape, bool)
    tr = np.zeros(shape, bool); te = np.zeros(shape, bool); bg = np.zeros(shape, bool)
    a[qr,dc]=vals; present[qr,dc]=True
    te[qr,dc]=p.label.eq('1'); bg[qr,dc]=p.label.eq('0')
    overlap = ref[ref.query_id.isin(qi) & ref.candidate_id.isin(di)]
    tr[overlap.query_id.map(qi).to_numpy(int),overlap.candidate_id.map(di).to_numpy(int)]=True
    if np.any(tr & (te | bg)):
        raise ValueError('Known associations overlap labeled evaluation pairs; remove these pairs or leave their label blank')
    if not te.any(): raise ValueError('At least one held-out association (label 1) is required')
    qdeg = ref.groupby('query_id').size().reindex(q,fill_value=0).to_numpy(int)
    ddeg = ref.groupby('candidate_id').size().reindex(d,fill_value=0).to_numpy(int)
    ds=Dataset(a,q,d,tr,te,bg if bg.any() else None,present & ~tr,{
        'format':'long CSV','predictions':str(predictions),'known_associations':str(known),
        'matrix_shape':list(shape),'scored_pairs':len(p),'reference_edges_total':len(ref),
        'reference_edges_in_panel':int(tr.sum()),'reference_edges_outside_panel':len(ref)-int(tr.sum()),
        'score_direction':score_direction,'background_rule':'explicit label 0 only'},qdeg,ddeg)
    ds.scored_mask=present
    return ds
