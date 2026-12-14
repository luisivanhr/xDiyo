"""54 fixed full-population fits, selected-state replay, and sealed evaluation."""
from pathlib import Path
from dataclasses import asdict
import json,time,os,traceback,gc
import numpy as np
import pandas as pd
import torch
from . import core,selection
from .backend import ResidualBackend
from .preparation import verify
from .events import SCHEMA
from gat_corners_propagation import metrics
from gat_corners_propagation.backend import context_for
from gat_corners_propagation.execution import control,continuation,verify_progress,raw_table,validate_saved
from gat_suite.fitting import setup,optimizer_receipt
from compare_gat_temporal import MemoryProbe,timed
from compare_gat_goals import digest_state
from xdiyo_analytics.training.resume_loop import run_resumable_iterations


def identity(run,job):
    run=Path(run)
    return dict(job=job,protocol=core.digest(run/'PROTOCOL.json'),freeze=core.digest(run/'FREEZE.json'),
        initial=core.digest(core.parent_initial(job)),preprocessor=core.digest(core.parent_pre(job)),
        monitor=core.MONITOR,feedback_source=SCHEMA['feedback_source'],gradient_policy=SCHEMA['gradient_policy'],
        populations={phase:core.digest(run/'shared/populations'/f'{job["fold"]}_{phase}.parquet') for phase in ('fit','inner')})


def save_model(run,job,backend):
    folder=Path(run)/job['path']/'model';folder.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.detach().cpu().clone() for k,v in backend.model.state_dict().items()},folder/'weights.pt')
    core.write_json(folder/'model.json',dict(schema=1,kind='research_own_feedback',identity=identity(run,job),
        config=asdict(backend.config),preprocessing=backend.preprocessor.state(),residual_schema=SCHEMA,
        weights_sha256=core.digest(folder/'weights.pt'),parameter_order=[n for n,_ in backend.model.named_parameters()],
        trained_through=backend.trained_through.isoformat(),fitting_boundary=backend.fitting_boundary.isoformat(),
        model_version=backend.model_version,condition=job['residual_condition']))


def load_model(run,job):
    folder=Path(run)/job['path']/'model';manifest=json.loads((folder/'model.json').read_text())
    assert manifest['identity']==identity(run,job) and manifest['weights_sha256']==core.digest(folder/'weights.pt')
    store=core.store_for(job);ctx,_=context_for(core.PARENT,core.parent_job(job),store)
    b=ResidualBackend(run,job,store);b.initialize(ctx);b.restore(torch.load(folder/'weights.pt',map_location=b.device,weights_only=True));b.model.eval()
    assert b.model_version==manifest['model_version']
    assert b.trained_through.isoformat()==manifest['trained_through'] and b.fitting_boundary.isoformat()==manifest['fitting_boundary']
    assert [n for n,_ in b.model.named_parameters()]==manifest['parameter_order']
    assert json.dumps(b.preprocessor.state(),sort_keys=True)==json.dumps(manifest['preprocessing'],sort_keys=True)
    return b


def store_replay(folder,result,prefix):
    for name in ('forecast_ledger','state_audit','latencies'):result[name].to_parquet(folder/f'{prefix}_{name}.parquet',index=False)
    core.write_json(folder/f'{prefix}_replay.json',dict(timing=result['timing'],ledger=result['ledger']))


def fit(run,job_id):
    run=Path(run);p=verify(run);setup(p);job=next(j for j in p['matrix'] if j['job_id']==job_id)
    if job['reused']:raise ValueError('Archived controls are not refitted')
    folder=run/job['path'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'fit.json').exists():raise ValueError('Completed fitting evidence is immutable')
    wanted=identity(run,job);previous=continuation(folder,wanted);number=len(list(folder.glob('attempt_*')))+1
    if number>3:raise RuntimeError('Three engineering attempts exhausted')
    attempt=folder/f'attempt_{number:02}';attempt.mkdir();resumed_updates=int(previous['active']['step']) if previous is not None and previous.get('active') else 0
    core.write_json(attempt/'attempt.json',dict(identity=wanted,resumed=previous is not None,resumed_updates=resumed_updates,pid=os.getpid(),started_at=pd.Timestamp.now(tz='UTC').isoformat()))
    store=core.store_for(job);context,pop=context_for(core.PARENT,core.parent_job(job),store)
    def observer(event):
        if not event.final:core.write_json(folder/'progress.json',dict(job=job_id,step=event.step,metrics=event.metrics,attempt=number,pid=os.getpid()))
    context.observer=observer
    def save(capture,*,complete):
        state=capture();name='completed_training' if complete else 'last_training';path=attempt/f'{name}.pt';temporary=path.with_suffix('.pt.tmp')
        torch.save(state,temporary);temporary.replace(path);core.write_json(attempt/f'{name}.json',dict(identity=wanted,sha256=core.digest(path),complete=complete))
    started=time.perf_counter();preparation=[]
    try:
        with MemoryProbe(p['resources']['rss_limit_gib']) as probe:
            def factory(seed):
                b=ResidualBackend(run,job,store);old=b.initialize
                def init(ctx):
                    t=time.perf_counter();old(ctx);preparation.append(time.perf_counter()-t)
                b.initialize=init;return b
            (b,history,summary),seconds=timed(lambda:run_resumable_iterations(factory,context,control(job['seed']),state=previous,save=save),'cuda:0')
            curve=history.pivot(index='step',columns='metric',values='value').reset_index();verify_progress(curve,summary)
            receipt=folder/'TRAINING_FINISHED.json'
            if not receipt.exists():core.write_json(receipt,dict(identity=wanted,fit_seconds=seconds,preparation_seconds=sum(preparation),
                cuda_allocated_peak=torch.cuda.max_memory_allocated(),cuda_reserved_peak=torch.cuda.max_memory_reserved(),memory=probe.result(),summary=summary))
            training=json.loads(receipt.read_text());assert training['identity']==wanted
            history.to_csv(folder/'history_long.csv',index=False);curve.to_csv(folder/'training.csv',index=False)
            selected,replay_seconds=timed(lambda:b.selected_replay('inner'),'cuda:0');store_replay(folder,selected,'selected_inner')
            scored={};league={}
            for phase in ('fit','inner'):
                values=selected['output'][phase]
                table=raw_table(pop[phase],values['probability'],values['rates'] if job['family']=='time_C' else None,store,b.config,job)
                # A marginal goal objective does not assert a joint goal model.
                table=table.drop(columns=['goal_joint_nll','predicted_covariance'],errors='ignore')
                table.to_parquet(folder/f'{phase}_raw.parquet',index=False);scored[phase]=metrics.scores(table)
                league[phase]={str(k):metrics.scores(g) for k,g in table.groupby('competition_id')}
            best=curve.set_index('step').loc[summary['best_step']]
            np.testing.assert_allclose(scored['inner']['log_loss'],best[core.MONITOR],rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(scored['fit']['log_loss'],best.post_update_train_ce,rtol=1e-5,atol=1e-6)
            canonical=torch.load(core.parent_initial(job),map_location='cpu',weights_only=True)
            if job['family']=='time_B':
                for name,value in b.model.state_dict().items():
                    if name.startswith('goal_head.'):assert torch.equal(value.cpu(),canonical[name])
                for name,value in b.model.named_parameters():
                    if name.startswith('goal_head.'):assert value not in b.optimizer.state
            save_model(run,job,b)
            optim=optimizer_receipt(b);params=sum(v.numel() for v in b.model.parameters())
            norms={n:float(v.detach().norm()) for n,v in b.model.named_parameters() if n.startswith('residual_')}
            initial_digest=b.initial_digest
            b.close();del b;gc.collect();torch.cuda.empty_cache()
            reload_started=time.perf_counter();restored=load_model(run,job)
            replay2,cold_replay=timed(lambda:restored.selected_replay('inner'),'cuda:0')
            for phase in ('fit','inner'):
                for name in ('logits','probability','rates'):np.testing.assert_array_equal(selected['output'][phase][name],replay2['output'][phase][name])
            pd.testing.assert_frame_equal(selected['forecast_ledger'].drop(columns=['pass_id']),replay2['forecast_ledger'].drop(columns=['pass_id']))
            try:restored.selected_replay('inner',public=True)
            except ValueError:pass
            else:raise AssertionError('Public selection-period boundary was weakened')
            result=dict(job=job,identity=wanted,summary=summary,selection_score=scored['inner']['log_loss'],raw_metrics=scored,by_league=league,
                initial_digest=initial_digest,optimizer=optim,training=training,selected_replay_seconds=replay_seconds,
                reload_and_cold_prefix_seconds=time.perf_counter()-reload_started,cold_prefix_seconds=cold_replay,
                total_fit_stage_seconds=time.perf_counter()-started,warm_update_seconds=float(curve.update_seconds.iloc[1:].mean()),parameters=params,
                residual_projection_norms=norms,feedback_source=SCHEMA['feedback_source'],gradient_policy=SCHEMA['gradient_policy'],
                residual_schema=SCHEMA,reload_exact=True,public_boundaries_verified=True,attempts=number,resumed_updates=resumed_updates,
                outer_scored=False,completed_at=pd.Timestamp.now(tz='UTC').isoformat())
            restored.close();core.write_json(folder/'fit.json',result)
        print(json.dumps(dict(job=job_id,status='fitted_inner_only',completed=len(curve),selected=summary['best_step'])),flush=True)
    except BaseException:
        (attempt/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def evaluate(run):
    run=Path(run);p=verify(run);selection.verify_gate(run);setup(p)
    for job in p['matrix']:
        folder=run/job['path'];folder.mkdir(parents=True,exist_ok=True);origin=core.artifact_folder(run,job)
        if (folder/'result.json').exists():
            assert json.loads((folder/'result.json').read_text())['selection_sha256']==core.digest(run/'SELECTION.json');continue
        store=core.store_for(job);cfg=core.job_config(job);pop=core.populations(run,job['fold'])
        if job['reused']:
            original=pd.read_parquet(origin/'outer_predictions.parquet');validate_saved(original,pop['outer'],job)
            outer=dict(probability=original[metrics.P_COLUMNS].to_numpy(),rates=original[['lambda_home','lambda_away']].to_numpy() if job['family']=='time_C' else None);seconds=0.
        else:
            b=load_model(run,job);replay,seconds=timed(lambda:b.selected_replay('outer',public=True),'cuda:0')
            store_replay(folder,replay,'selected_outer');outer=replay['output']['outer']
            # A longer rollout may never revise an earlier issued forecast.
            prior=pd.read_parquet(folder/'selected_inner_forecast_ledger.parquet').set_index(list(core.MATCH_KEYS))
            later=replay['forecast_ledger'].set_index(list(core.MATCH_KEYS)).loc[prior.index]
            np.testing.assert_array_equal(prior[['p_home','p_draw','p_away']],later[['p_home','p_draw','p_away']]);b.close();del b;gc.collect();torch.cuda.empty_cache()
        evaluated={}
        for phase in ('fit','inner','outer'):
            if phase=='outer':probability,rates=outer['probability'],outer['rates']
            else:
                source=pd.read_parquet(origin/f'{phase}_raw.parquet');validate_saved(source,pop[phase],job)
                probability=source[metrics.P_COLUMNS].to_numpy();rates=source[['lambda_home','lambda_away']].to_numpy() if job['family']=='time_C' else None
            table=raw_table(pop[phase],probability,rates if job['family']=='time_C' else None,store,cfg,job)
            table=table.drop(columns=['goal_joint_nll','predicted_covariance'],errors='ignore');table.to_parquet(folder/f'{phase}_predictions.parquet',index=False)
            evaluated[phase]=dict(raw=metrics.scores(table))
        core.write_json(folder/'result.json',dict(job=job,fit_sha256=core.digest(origin/'fit.json'),selection_sha256=core.digest(run/'SELECTION.json'),metrics=evaluated,
            outer_seconds=seconds,reused=job['reused'],evaluated_at=pd.Timestamp.now(tz='UTC').isoformat()))
        print(json.dumps(dict(job=job['job_id'],status='evaluated_after_global_selection')),flush=True)
