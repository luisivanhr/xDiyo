"""Six predeclared signed comparisons; negative always favors the addition."""
from .core import RECIPES

def declared():
    rows=[]
    for recipe in RECIPES:
        cell=lambda c:f'{recipe}/d32/E_FOR/{c}'
        for kind,terms in [('corners_added',{cell('COR_FA'):1,cell('REF'):-1}),
                           ('updated_sender_added',{cell('REF'):1,cell('PRIOR'):-1})]:
            rows.append(dict(kind=kind,recipe=recipe,label=f'{recipe}: {kind}',terms=terms,
                metrics=['log_loss','rps','draw_log_loss']))
    return rows
