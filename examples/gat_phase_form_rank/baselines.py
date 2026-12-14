"""Matched regular-season comparators; reuse only identity-equivalent models."""
from pathlib import Path
import json,shutil,time,warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from . import core,metrics,selection
from gat_suite.baselines import rolling_features
from gat_cross_league.baselines import design,frequencies
from gat_all_league.baselines import probabilities
from gat_cross_league.execution import calibration_by_league,prediction_table


def prepare(run):
    run=Path(run);p,store=core.load(run);root=run/'shared/baselines'
    if (root/'PREPARED.json').exists(): return
    records=[];comparisons=[];references=[];start=time.perf_counter()
    for fold in core.FOLDS:
        dest=root/fold;dest.mkdir(parents=True,exist_ok=True)
        source=core.BASELINES/'02_baselines'/fold
        shutil.copyfile(source/'rolling_transform.joblib',dest/'rolling_transform.joblib')
        transform=joblib.load(dest/'rolling_transform.joblib');pop=core.populations(run,fold)
        features={}
        for phase,frame in pop.items():
            values=rolling_features(store,core.config(),frame)
            np.save(dest/f'{phase}_rolling.npy',values)
            features[phase]=design(values,frame,transform,p['competitions'])
            np.save(dest/f'{phase}_design.npy',features[phase])
            old=core.populations(core.BASELINES,fold)[phase]
            ix=core.keys(old).get_indexer(core.keys(frame));assert (ix>=0).all()
            unaffected=~frame.competition_id.isin([36,38]).to_numpy()
            np.testing.assert_array_equal(values[unaffected],np.load(source/f'{phase}_rolling.npy')[ix[unaffected]])
            np.testing.assert_array_equal(features[phase][unaffected],np.load(source/f'{phase}_design.npy')[ix[unaffected]])
            comparisons.append(dict(fold=fold,phase=phase,unchanged_rows=int(unaffected.sum()),regular_only=True))
        specs=[(method,str(k),k) for k in p['competitions'] for method in ('logistic','frequency')]+[('logistic','pooled',None)]
        for method,label,league in specs:
            folder=dest/f'{method}_{label}';folder.mkdir(exist_ok=True)
            old=source/f'{method}_{label}';updated=league is None or league in (36,38)
            ix=np.flatnonzero(np.ones(len(pop['fit']),bool) if league is None else pop['fit'].competition_id.eq(league))
            fitting=pop['fit'].iloc[ix];y=core.truth(fitting);began=time.perf_counter()
            if not updated:
                previous=core.populations(core.BASELINES,fold)['fit']
                previous=previous.loc[previous.competition_id.eq(league)].reset_index(drop=True)
                pd.testing.assert_frame_equal(previous,fitting.reset_index(drop=True))
                for name in ('model.json','model.joblib'):
                    if (old/name).exists():
                        shutil.copyfile(old/name,folder/name)
                        references.append(dict(path=(old/name).relative_to(core.ROOT).as_posix(),sha256=core.digest(old/name)))
                state=json.loads((folder/'model.json').read_text())
                if state['fit_count']!=len(fitting): raise ValueError('Reused comparator population differs.')
            else:
                counts=np.bincount(y,minlength=3);fallback=bool(method=='logistic' and (counts==0).any())
                state=dict(method=method,league=label,class_counts=counts.tolist(),fit_count=len(y),
                    fitting_identity=core.frame_hash(fitting),fallback=fallback)
                if method=='frequency' or fallback:
                    prob,smoothing=frequencies(y)
                    if fallback: prob=(counts+.5)/(len(y)+1.5);smoothing=.5
                    state.update(probabilities=prob.tolist(),smoothing=smoothing)
                else:
                    model=LogisticRegression(C=1.,max_iter=500,random_state=17)
                    with warnings.catch_warnings(record=True) as notices:model.fit(features['fit'][ix],y)
                    extended=bool(model.n_iter_.max()>=500)
                    if extended:
                        model=LogisticRegression(C=1.,max_iter=2000,random_state=17)
                        with warnings.catch_warnings(record=True) as more:model.fit(features['fit'][ix],y)
                        notices.extend(more)
                    if model.n_iter_.max()>=model.max_iter or model.classes_.tolist()!=[0,1,2]:
                        raise RuntimeError('Declared logistic numerical policy failed.')
                    joblib.dump(model,folder/'model.joblib')
                    state.update(C=1.,max_iter=model.max_iter,n_iter=model.n_iter_.tolist(),iteration_extension=extended,
                        classes=model.classes_.tolist(),warnings=[str(v.message) for v in notices])
                core.write_json(folder/'model.json',state)
            core.write_json(folder/'fit.json',dict(fold=fold,method=method,league=label,updated=updated,
                source=str(old),fitting_seconds=time.perf_counter()-began,state_sha256=core.digest(folder/'model.json')))
            records.append(dict(fold=fold,method=method,league=label,path=folder.relative_to(run).as_posix(),updated=updated))
        for league in p['competitions']:
            folder=dest/f'goal_mean_{league}';folder.mkdir(exist_ok=True)
            frame=pop['fit'].loc[pop['fit'].competition_id.eq(league)]
            means=frame[['goals_for','goals_against']].to_numpy(float).mean(0)
            core.write_json(folder/'model.json',dict(observed_mean=means.tolist(),predictive_rates=np.maximum(means,1e-6).tolist(),
                floor_applied=(means==0).tolist(),fit_count=len(frame),fitting_identity=core.frame_hash(frame)))
        print(json.dumps(dict(stage='baselines_prepared',fold=fold)),flush=True)
    assert len(records)==54 and sum(r['updated'] for r in records)==10
    core.write_json(run/'shared/checks/baseline_reuse.json',dict(reused_outcome_models=44,updated_outcome_models=10,
        logistic_fits=6,frequency_recomputations=4,goal_means='Fitting-only exact side means, 26 references',
        input_comparisons=comparisons,references=references,no_new_outer_predictions=True))
    core.write_json(root/'PREPARED.json',dict(models=records,seconds=time.perf_counter()-start))


def evaluate(run):
    run=Path(run);core.verify_reporting_gate(run);selection.verify_gate(run);p,store=core.load(run,frozen=True)
    root=run/'shared/baselines';prepared=json.loads((root/'PREPARED.json').read_text())
    if (root/'COMPLETE.json').exists():return
    for item in prepared['models']:
        folder=run/item['path'];state=json.loads((folder/'model.json').read_text())
        pop=core.populations(run,item['fold']);league=None if item['league']=='pooled' else int(item['league'])
        subsets={phase:np.flatnonzero(np.ones(len(f),bool) if league is None else f.competition_id.eq(league)) for phase,f in pop.items()}
        probs={phase:probabilities(folder,state,np.load(root/item['fold']/f'{phase}_design.npy')[ix]) for phase,ix in subsets.items()}
        inner=pop['inner'].iloc[subsets['inner']].reset_index(drop=True)
        calibrators=calibration_by_league(inner,probs['inner']);core.write_json(folder/'calibration.json',calibrators)
        scores={}
        for phase,ix in subsets.items():
            table=prediction_table(pop[phase].iloc[ix].reset_index(drop=True),probs[phase],None,calibrators,store,core.config())
            table['fold']=item['fold'];table['seed']=17;metrics.add_rps(table)
            table.to_parquet(folder/f'{phase}_predictions.parquet',index=False);scores[phase]=metrics.table_scores(table)
        core.write_json(folder/'result.json',dict(**item,metrics=scores,selection_sha256=core.digest(run/'SELECTION.json')))
    for fold in core.FOLDS:
        for league in p['competitions']:
            folder=root/fold/f'goal_mean_{league}';state=json.loads((folder/'model.json').read_text())
            for phase,frame in core.populations(run,fold).items():
                table=frame.loc[frame.competition_id.eq(league)].copy()
                rates=np.tile(state['predictive_rates'],(len(table),1));table[['lambda_home','lambda_away']]=rates
                table[['goals_home','goals_away']]=table[['goals_for','goals_against']].to_numpy()
                for key,value in metrics.base.count_rows(rates,table[['goals_for','goals_against']].to_numpy(float)).items():table[key]=value
                table['fold']=fold;table.to_parquet(folder/f'{phase}_predictions.parquet',index=False)
    core.write_json(root/'COMPLETE.json',dict(**prepared,selection_sha256=core.digest(run/'SELECTION.json')))
