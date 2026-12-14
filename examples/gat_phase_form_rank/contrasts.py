"""Predeclared signed contrasts; no result-dependent pruning or added grid."""


def declared():
    rows=[]
    def add(label,terms,draw=False):
        rows.append(dict(label=label,terms=terms,metrics=['log_loss','rps']+(['draw_log_loss'] if draw else [])))
    def pair(a,b,draw=False): add(f'{a} - {b}',{a:1,b:-1},draw)
    time_routes=('CD','D1','D5','D10','D20','E1','DE1','CD_DW')
    for q in ('B','C'):
        time=f'time_{q}';snap=f'snapshot_{q}'
        for route in time_routes: pair(f'{time}/{route}',f'{time}/N',route=='CD_DW')
        for route in ('D1','E1','CD_DW'): pair(f'{snap}/{route}',f'{snap}/N',route=='CD_DW')
        for family in (time,snap): pair(f'{family}/E1',f'{family}/D1')
        pair(f'{time}/DE1',f'{time}/D1',True);pair(f'{time}/DE1',f'{time}/E1')
        pair(f'{time}/CD_DW',f'{time}/D_SELECTED');pair(f'{time}/CD_DW',f'{time}/CD')
        for route in ('N','D1','E1','CD_DW'): pair(f'{time}/{route}',f'{snap}/{route}')
        add(f'{q}: time-vs-snapshot E1-D1 interaction',
            {f'{time}/E1':1,f'{time}/D1':-1,f'{snap}/E1':-1,f'{snap}/D1':1})
    for mode,routes in (('time',('N',*time_routes)),('snapshot',('N','D1','E1','CD_DW'))):
        for route in routes:
            pair(f'{mode}_C/{route}',f'{mode}_B/{route}',
                (mode=='time' and route in ('N','DE1','CD_DW')) or (mode=='snapshot' and route=='CD_DW'))
    for mode,routes in (('time',('CD','D1','E1','DE1','CD_DW')),('snapshot',('D1','E1','CD_DW'))):
        for route in routes:
            add(f'{mode}/{route}: feature-by-goal interaction',
                {f'{mode}_C/{route}':1,f'{mode}_C/N':-1,f'{mode}_B/{route}':-1,f'{mode}_B/N':1})
    for model in ('time_B/CD_DW','time_C/CD_DW','snapshot_B/CD_DW','snapshot_C/CD_DW','selected'):
        for baseline in ('pooled_logistic','league_logistic'): pair(model,baseline)
    assert len(rows)==75 and sum('draw_log_loss' in r['metrics'] for r in rows)==10
    assert len({r['label'] for r in rows})==len(rows)
    return rows
