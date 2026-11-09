"""The 33 fixed signed paired contrasts, for all three declared scores."""
from .core import RECIPES,WIDTHS

def declared():
    rows=[]
    def cell(recipe,width,shot):return f'{recipe}/d{width}/{shot}'
    def add(kind,terms):rows.append(dict(kind=kind,label=' + '.join(f'{sign:+d} {name}' for name,sign in terms.items()),terms=terms,metrics=['log_loss','rps','draw_log_loss']))
    for recipe in RECIPES:
        add('capacity_S0',{cell(recipe,16,'S0'):1,cell(recipe,32,'S0'):-1})
        for width in WIDTHS:
            for shot in ('E_FOR','D_FOR10'):add('shots_vs_S0',{cell(recipe,width,shot):1,cell(recipe,width,'S0'):-1})
            add('edge_vs_decoder',{cell(recipe,width,'E_FOR'):1,cell(recipe,width,'D_FOR10'):-1})
        for shot in ('E_FOR','D_FOR10'):
            add('capacity_with_shots',{cell(recipe,16,shot):1,cell(recipe,32,shot):-1})
            add('width_shots_interaction',{cell(recipe,16,shot):1,cell(recipe,16,'S0'):-1,cell(recipe,32,shot):-1,cell(recipe,32,'S0'):1})
    assert len(rows)==33 and len({r['label'] for r in rows})==33
    return rows
