"""Inventory additional engineering work independently of the 54-fit matrix."""
from pathlib import Path
import json
import pandas as pd
from . import core


def inventory(run):
    run=Path(run);rows=[]
    for folder in sorted((run/'00_speedup/parity').glob('*/*')):
        if not folder.is_dir():continue
        receipt=folder/'PASS.json';proof=json.loads(receipt.read_text()) if receipt.exists() else {}
        traces=list(folder.glob('[0-9][0-9][0-9].pt'))
        if not traces:continue
        kind='full_trajectory' if folder.parent.name.startswith('full_') else 'short_parity'
        seconds=proof.get('seconds',proof.get('seconds_including_verification'))
        scope='recorded verification stage wall time'
        if seconds is None and (folder/'history.csv').exists():
            history=pd.read_csv(folder/'history.csv')
            seconds=float(history.loc[history.metric.eq('update_seconds'),'value'].sum())
            scope='recorded optimizer-update times only; failed inference and other overhead excluded'
        rows.append(dict(category=kind,path=folder.relative_to(run).as_posix(),optimizer_updates=len(traces),
            status='passed' if proof else 'preserved partial or failed verification',measured_seconds=seconds,time_scope=scope))
    for path in sorted((run/'00_speedup/benchmarks').glob('*.csv')):
        values=pd.read_csv(path)
        updates=values.loc[values.task.eq('complete_update')] if 'task' in values else values
        rows.append(dict(category='interleaved_timing',path=path.relative_to(run).as_posix(),optimizer_updates=len(updates),
            status='recorded',measured_seconds=float(values.seconds.sum()),time_scope='timed updates and inference only; initialization and housekeeping excluded'))
    gate=run/'00_speedup/short_gate.json'
    if gate.exists() and json.loads(gate.read_text()).get('resume_exact'):
        rows.append(dict(category='short_resume',path=gate.relative_to(run).as_posix(),optimizer_updates=1,status='passed',
            measured_seconds=None,time_scope='runtime not separately recorded'))
    for receipt in sorted((run/'checks/real_smoke').glob('**/PASS.json')):
        value=json.loads(receipt.read_text());rows.append(dict(category='recurrent_correctness',path=receipt.relative_to(run).as_posix(),
            optimizer_updates=value['full_population_updates']+value['plus_resume_updates'],status=value['status'],
            measured_seconds=value['seconds'],time_scope='complete verification case including selected replay and resume'))
    receipt=run/'checks/development_smoke.json'
    if receipt.exists():
        value=json.loads(receipt.read_text());rows.append(dict(category='development_smoke',path=receipt.relative_to(run).as_posix(),
            optimizer_updates=value['updates'],status=value['status'],measured_seconds=value['elapsed'],time_scope='single full recurrent update only'))
    frame=pd.DataFrame(rows)
    if len(frame):frame.to_csv(run/'00_speedup/engineering_work.csv',index=False)
    core.write_json(run/'00_speedup/engineering_work.json',dict(
        additional_to_scientific_fits=True,recorded_optimizer_updates=int(frame.optimizer_updates.sum()) if len(frame) else 0,
        recorded_seconds_subtotal=float(frame.measured_seconds.sum()) if len(frame) else 0,
        limitation='Recorded durations have the explicit row-specific scopes. They are not a complete elapsed-time total; focused toy tests, unrecorded startup work and failed-check overhead are excluded.',
        records=frame.astype(object).where(pd.notna(frame),None).to_dict('records') if len(frame) else []))
    return frame
