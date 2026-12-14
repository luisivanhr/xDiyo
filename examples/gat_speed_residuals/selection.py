"""All fitting evidence and choices sealed before the outer prediction gate."""
from pathlib import Path
import json
import numpy as np
from . import core
from gat_phase_form_rank.selection import _seal

def choose(records,fold,cells=core.CELL_TIES):
    scores={}
    for cell in cells:
        values=[r['selection_score'] for r in records if r['job']['fold']==fold and r['job']['configuration']==cell]
        if len(values)!=3 or not np.isfinite(values).all():raise ValueError('Selection requires all three matched seeds')
        scores[cell]=float(np.mean(values))
    return min(cells,key=lambda c:scores[c]),scores

def seal(run):
    from .preparation import verify
    run=Path(run);p=verify(run);records=[];receipts={};weights={};status={}
    for job in p['matrix']:
        folder=core.artifact_folder(run,job);records.append(dict(core.read_fit(run,job),job=job))
        receipts[str((folder/'fit.json').resolve())]=core.digest(folder/'fit.json')
        weights[str((folder/'model/weights.pt').resolve())]=core.digest(folder/'model/weights.pt')
        status[job['job_id']]='reused' if job['reused'] else 'completed'
    selected={};scores={};restricted={}
    for fold in core.FOLDS:
        selected[fold],scores[fold]=choose(records,fold)
        restricted[fold]={r:choose(records,fold,[c for c in core.CELL_TIES if c.startswith(r+'/')])[0] for r in core.RECIPES}
    return _seal(run/'SELECTION.json',dict(selected=selected,scores=scores,restricted=restricted,fit_receipts=receipts,weights=weights,job_status=status,
        protocol_sha256=core.digest(run/'PROTOCOL.json'),freeze_sha256=core.digest(run/'FREEZE.json'),tie_order=list(core.CELL_TIES),
        feedback_source=p['feedback_source'],gradient_policy=p['gradient_policy'],contrasts=p['contrasts'],
        selection_population='Own-fold inner raw HDA CE only; all 72 records complete'))

def verify_gate(run):
    run=Path(run);body=json.loads((run/'SELECTION.json').read_text())
    for key,name in [('protocol_sha256','PROTOCOL.json'),('freeze_sha256','FREEZE.json')]:
        if core.digest(run/name)!=body[key]:raise ValueError('Sealed selection protocol changed')
    assert len(body['job_status'])==72 and all(s in ('completed','reused') for s in body['job_status'].values())
    for kind in ('fit_receipts','weights'):
        for path,sha in body[kind].items():
            if core.digest(Path(path))!=sha:raise ValueError('Sealed fitting evidence changed')
    return body
