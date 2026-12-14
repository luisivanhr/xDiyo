"""Seal all own-fold decisions before any new outer predictions."""
from pathlib import Path
import json
import numpy as np
from . import core
from gat_phase_form_rank.selection import _seal

def choose(records,fold,cells=core.CELL_TIES):
    scores={}
    for cell in cells:
        values=[r['selection_score'] for r in records if r['job']['fold']==fold and r['job']['configuration']==cell]
        if len(values)!=3 or not np.isfinite(values).all():raise ValueError('Only complete three-seed cells can be selected.')
        scores[cell]=float(np.mean(values))
    return min(cells,key=lambda c:scores[c]),scores

def seal(run):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());records=[];receipts={};weights={}
    for job in p['matrix']:
        folder=core.artifact_folder(run,job);records.append(dict(core.read_fit(run,job),job=job))
        receipts[str((folder/'fit.json').resolve())]=core.digest(folder/'fit.json')
        weights[str((folder/'model/weights.pt').resolve())]=core.digest(folder/'model/weights.pt')
    selected={};scores={};restricted={}
    for fold in core.FOLDS:
        selected[fold],scores[fold]=choose(records,fold)
        subsets={f'{recipe}/width_choice_S0':[c for c in core.CELL_TIES if c.startswith(recipe+'/') and c.endswith('/S0')] for recipe in core.RECIPES}
        subsets.update({f'{recipe}/d{width}/shot_choice':[c for c in core.CELL_TIES if c.startswith(f'{recipe}/d{width}/')] for recipe in core.RECIPES for width in core.WIDTHS})
        restricted[fold]={name:choose(records,fold,cells)[0] for name,cells in subsets.items()}
    return _seal(run/'SELECTION.json',dict(selected=selected,scores=scores,restricted=restricted,fit_receipts=receipts,weights=weights,
        protocol_sha256=core.digest(run/'PROTOCOL.json'),freeze_sha256=core.digest(run/'FREEZE.json'),tie_order=list(core.CELL_TIES),
        rank_windows=core.WINDOWS,working_recommendation=selected[core.FOLDS[-1]],selection_population='Own-fold inner raw outcome CE only'))

def verify_gate(run):
    run=Path(run);body=json.loads((run/'SELECTION.json').read_text())
    for key,name in [('protocol_sha256','PROTOCOL.json'),('freeze_sha256','FREEZE.json')]:
        if core.digest(run/name)!=body[key]:raise ValueError('Selection protocol changed.')
    for kind in ('fit_receipts','weights'):
        for path,expected in body[kind].items():
            if core.digest(Path(path))!=expected:raise ValueError('Selected fitting evidence changed.')
    return body
