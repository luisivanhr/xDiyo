"""Own-fold raw-inner selection; immutable gates before combination and outer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import core


def choose_window(records,fold):
    scores={}
    for window in core.WINDOW_TIES:
        values=[r['selection_score'] for r in records if r['job']['fold']==fold
            and r['job']['family']=='time_B' and r['job']['route']==f'D{window}']
        if len(values)!=3 or not np.isfinite(values).all(): raise ValueError('Window screen requires all three finite matched seeds.')
        scores[window]=float(np.mean(values))
    return min(core.WINDOW_TIES,key=lambda w:scores[w]),scores


def _records(run,jobs):
    records=[];receipts={}
    for job in jobs:
        path=core.fit_folder(run,job)/'fit.json'
        record=json.loads(path.read_text())
        records.append(dict(record,job=job))
        receipts[str(path.resolve())]=core.digest(path)
    return records,receipts


def _seal(path,body):
    if path.exists():
        saved=json.loads(path.read_text());body['sealed_at']=saved['sealed_at']
        if saved!=body: raise ValueError('A sealed selection cannot be changed.')
        return body
    body['sealed_at']=pd.Timestamp.now(tz='UTC').isoformat()
    core.write_json(path,body)
    return body


def seal_windows(run):
    run=Path(run)
    jobs=[j for j in core.matrix() if j['family']=='time_B' and j['route'] in ('D1','D5','D10','D20')]
    records,receipts=_records(run,jobs)
    selected={};scores={}
    for fold in core.FOLDS: selected[fold],scores[fold]=choose_window(records,fold)
    body=dict(selected=selected,scores=scores,fit_receipts=receipts,
        protocol_sha256=core.digest(run/'PROTOCOL.json'),freeze_sha256=core.digest(run/'FREEZE.json'),
        rule='mean independently scored selected inner raw CE over three seeds',tie_order=list(core.WINDOW_TIES))
    # JSON object keys are strings, including rank windows.
    body=json.loads(json.dumps(body))
    return _seal(run/'WINDOW_SELECTION.json',body)


def verify_window_gate(run):
    run=Path(run);decision=json.loads((run/'WINDOW_SELECTION.json').read_text())
    for path,expected in decision['fit_receipts'].items():
        if core.digest(Path(path))!=expected: raise ValueError('Window selection fitting evidence changed.')
    if core.digest(run/'PROTOCOL.json')!=decision['protocol_sha256'] or core.digest(run/'FREEZE.json')!=decision['freeze_sha256']:
        raise ValueError('Window selection protocol/source changed.')
    return decision


def choose_cell(records,fold,allowed=core.CELL_TIES):
    scores={}
    for cell in allowed:
        values=[r['selection_score'] for r in records if r['job']['fold']==fold and r['job']['configuration']==cell]
        if len(values)!=3 or not np.isfinite(values).all(): raise ValueError('Cell selection requires all three finite matched seeds.')
        scores[cell]=float(np.mean(values))
    return min(allowed,key=lambda c:scores[c]),scores


def seal(run):
    run=Path(run);verify_window_gate(run)
    records,receipts=_records(run,core.matrix())
    selected={};scores={};restricted={}
    subsets={name:tuple(c for c in core.CELL_TIES if predicate(c)) for name,predicate in
        [('B_only',lambda c:'_B/' in c),('C_only',lambda c:'_C/' in c),
         ('time',lambda c:c.startswith('time_')),('snapshot',lambda c:c.startswith('snapshot_'))]}
    for fold in core.FOLDS:
        selected[fold],scores[fold]=choose_cell(records,fold)
        restricted[fold]={name:choose_cell(records,fold,cells)[0] for name,cells in subsets.items()}
    body=dict(selected=selected,scores=scores,restricted=restricted,fit_receipts=receipts,
        window_selection_sha256=core.digest(run/'WINDOW_SELECTION.json'),protocol_sha256=core.digest(run/'PROTOCOL.json'),
        freeze_sha256=core.digest(run/'FREEZE.json'),tie_order=list(core.CELL_TIES),
        working_recommendation=selected[core.FOLDS[-1]],selection_population='own fold inner only',
        cross_fold_overlap='Fold 2 inner overlaps Fold 1 outer; no cross-fold holdout claim')
    return _seal(run/'SELECTION.json',body)


def verify_gate(run):
    run=Path(run);verify_window_gate(run)
    body=json.loads((run/'SELECTION.json').read_text())
    for key,name in [('protocol_sha256','PROTOCOL.json'),('freeze_sha256','FREEZE.json'),('window_selection_sha256','WINDOW_SELECTION.json')]:
        if core.digest(run/name)!=body[key]: raise ValueError('Final selection gate changed.')
    for path,expected in body['fit_receipts'].items():
        if core.digest(Path(path))!=expected: raise ValueError('Final selection fitting evidence changed.')
    return body
