"""One local CUDA fitting worker; inner-only fits precede sealed outer evaluation."""
from pathlib import Path
import json,os,subprocess,sys
import psutil
import pandas as pd
from . import core,execution,selection
from .preparation import verify

def _execute(run):
    run=Path(run).resolve();p=verify(run)
    ledger=pd.read_csv(run/'RUN_MANIFEST.csv');assert set(ledger.job_id)=={j['job_id'] for j in p['matrix']}
    for column in ('attempts','resumed_updates','completed_updates','selected_update'):
        if column not in ledger:ledger[column]=0
    prior=json.loads((run/'PROGRESS.json').read_text())
    for pid in (prior.get('orchestrator_pid'),(prior.get('worker') or {}).get('pid')):
        if pid and pid!=os.getpid():
            try:
                command=' '.join(psutil.Process(pid).cmdline())
                if 'run_gat_speed_residuals.py' in command and str(run) in command:
                    raise RuntimeError(f'Matching worker already active: {pid}')
            except psutil.NoSuchProcess:pass
    core.status(run,orchestrator_pid=os.getpid(),worker=None)
    environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def child(command,log,stage,job=None):
        with log.open('w',encoding='utf-8') as stream:
            args=[sys.executable,str(core.ROOT/'examples/run_gat_speed_residuals.py'),command,'--run',str(run)]
            if job:args+=['--job',job]
            process=subprocess.Popen(args,cwd=core.ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            core.status(run,stage=stage,worker=dict(pid=process.pid,job=job,log=log.relative_to(run).as_posix()))
            code=process.wait()
        core.status(run,worker=None)
        if code:raise RuntimeError(f'{stage} failed with code {code}; inspect {log}. Preserve completed fits and resume after engineering recovery.')
    def publish():
        temporary=run/'RUN_MANIFEST.csv.tmp';ledger.to_csv(temporary,index=False);temporary.replace(run/'RUN_MANIFEST.csv')
        core.status(run,completed=int(ledger.status.isin(['completed','reused']).sum()),new_completed=int(ledger.status.eq('completed').sum()),reused=int(ledger.status.eq('reused').sum()),failed=int(ledger.status.eq('failed').sum()),blocked=int(ledger.status.eq('blocked').sum()))
    def completed_fields(index,job):
        result=core.read_fit(run,job)
        ledger.loc[index,'attempts']=0 if job['reused'] else result['attempts']
        ledger.loc[index,'resumed_updates']=0 if job['reused'] else result.get('resumed_updates',0)
        ledger.loc[index,'completed_updates']=result['summary']['attempts'][0]['steps']
        ledger.loc[index,'selected_update']=result['summary']['best_step']
    try:
        previous_stage=None
        for job in p['matrix']:
            if previous_stage is not None and job['stage']!=previous_stage:
                from .reporting import interim
                interim(run,previous_stage)
            previous_stage=job['stage']
            folder=run/job['path'];folder.mkdir(parents=True,exist_ok=True);index=ledger.index[ledger.job_id.eq(job['job_id'])][0]
            if job['reused']:
                receipt=json.loads((folder/'REUSED.json').read_text())
                assert receipt['source_fit_sha256']==core.digest(core.artifact_folder(run,job)/'fit.json')
                ledger.loc[index,'status']='reused';completed_fields(index,job);publish();continue
            if (folder/'fit.json').exists():
                result=json.loads((folder/'fit.json').read_text());assert result['identity']==execution.identity(run,job)
                ledger.loc[index,'status']='completed';completed_fields(index,job);publish();continue
            attempt=len(list(folder.glob('attempt_*')))+1
            if attempt>3:
                ledger.loc[index,'status']='blocked';publish();continue
            ledger.loc[index,'status']='running';ledger.loc[index,'attempts']=attempt;publish()
            print(json.dumps(dict(stage='fit',job=job['job_id'],attempt=attempt,completed=int(ledger.status.eq('completed').sum()),planned=54)),flush=True)
            try:child('fit',folder/f'worker_{attempt:02}.log','fitting',job['job_id'])
            except BaseException:
                ledger.loc[index,'status']='failed';publish();continue
            assert (folder/'fit.json').exists();ledger.loc[index,'status']='completed';completed_fields(index,job);publish()
        from .reporting import interim
        interim(run,4)
        if not ledger.status.isin(['completed','reused']).all():raise RuntimeError('Incomplete declared cells; completed unaffected work retained. Repair before selection.')
        selection.seal(run)
        child('evaluate',run/'evaluation.log','evaluation_after_selection')
        child('report',run/'report.log','reporting')
        child('audit',run/'audit.log','final_audit')
        core.status(run,stage='complete_reviewed',worker=None,orchestrator_pid=None,completed=72)
        print(json.dumps(dict(status='complete_reviewed',new_fits=54,reused=18)),flush=True)
    except BaseException:
        core.status(run,stage='engineering_attention',orchestrator_pid=None,worker=None)
        incomplete=dict(status='incomplete',jobs=ledger[['job_id','status']].to_dict('records'),
            completed_new=int(ledger.status.eq('completed').sum()),reused=int(ledger.status.eq('reused').sum()),
            remaining_command=f'python examples/run_gat_speed_residuals.py resume --run {run}',
            remaining_work='Resolve the recorded engineering failure; resume unfinished declared fits, sealed selection, evaluation, reports and final audit as applicable.')
        core.write_json(run/'INCOMPLETE.json',incomplete);core.write_json(run/'COMPLETE.json',incomplete)
        raise

def fitting_sequence(run):
    """Cross-process file lock also works when process inventories are sandboxed."""
    path=Path(run)/'execution.lock'
    with path.open('a+b') as handle:
        if handle.tell()==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:raise RuntimeError('This experiment already has an active orchestrator') from exc
            try:return _execute(run)
            finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise RuntimeError('This experiment already has an active orchestrator') from exc
            try:return _execute(run)
            finally:fcntl.flock(handle,fcntl.LOCK_UN)


def execute(run):
    from . import preparation,engineering,component_gates,checks,reporting
    run=Path(run).resolve();preparation.prepare(run)
    if (run/'COMPLETE.json').exists() and json.loads((run/'COMPLETE.json').read_text())['status']=='complete_reviewed':return
    if not (run/'FREEZE.json').exists():
        if not (run/'00_speedup/accepted_changes.json').exists():engineering.run(run)
        if not (run/'00_speedup/COMPONENT_GATE.json').exists():component_gates.run(run)
        reporting.speed_report(run);checks.check(run);preparation.freeze(run)
        reporting.interim(run)
    fitting_sequence(run)


def dispatch(args):
    if args.command in ('run','resume'):return execute(args.run)
    if args.command=='fit':return execution.fit(args.run,args.job)
    if args.command=='evaluate':return execution.evaluate(args.run)
    from . import reporting,checks
    if args.command=='check':return checks.check(args.run)
    if args.command=='report':return reporting.report(args.run) if (args.run/'SELECTION.json').exists() else reporting.interim(args.run)
    if args.command=='audit':return reporting.audit(args.run)
    raise ValueError('Unknown driver command')
