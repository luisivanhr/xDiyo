from . import core

def declared():
    pairs=[]
    for recipe in core.RECIPES:
        for a,b,kind in [('R_EDGE','R_NONE','primary'),('R_LAST','R_NONE','primary'),('R_EWMA5','R_NONE','primary'),
                         ('R_EWMA5','R_LAST','summary'),('R_EDGE','R_LAST','placement'),('R_EDGE','R_EWMA5','placement')]:
            pairs.append(dict(label=f'{recipe}: {a} - {b}',kind=kind,recipe=recipe,
                terms={f'{recipe}/{a}':1,f'{recipe}/{b}':-1},metrics=['log_loss','rps','draw_log_loss']))
    assert len(pairs)==18 and sum(p['kind']=='primary' for p in pairs)==9
    return pairs
