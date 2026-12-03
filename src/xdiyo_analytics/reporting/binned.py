"""Standalone study-explorer view of native binned feature snapshots."""
from dataclasses import replace
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import BinnedAggregate, QuantileBins, Stat, evaluate_features
from ..features.binned import REDUCERS
from .contracts import AnalysisReport, Artifact, StudyResult, StudyRun


def binned_explorer(history, profile, *, team_id, competition_id, value_label, value_unit,
                    class_label, **evaluation_options):
    """Explore a team's chronological windows using the complete reference history."""
    selected = np.flatnonzero((history.team_id.eq(team_id) & history.competition_id.eq(competition_id)).to_numpy())
    order = np.argsort(history.kickoff_at.iloc[selected].to_numpy(), kind='stable')
    selected = selected[order]
    if not len(selected):
        raise ValueError('The selected team and competition have no history')
    features = {key: replace(profile, aggregation=key, shrinkage=profile.shrinkage if key == 'mean' else 0)
                for key in REDUCERS}
    diagnostics = {}
    evaluate_features(history, features, binned_diagnostics=diagnostics, **evaluation_options)
    frames = []
    for pos in selected:
        snap = diagnostics['mean'][pos]
        frames.append(dict(target=str(history.event_id.iloc[pos]), window=list(map(str, snap['event_ids'])),
                           edges=snap['edges'], occupancy=snap['occupancy'], valid=snap['valid_count'],
                           aggregates={key: [v if np.isfinite(v) else None for v in diagnostics[key][pos]['aggregates']]
                                       for key in features}))
        if profile.shrinkage:
            frames[-1]["raw_mean"] = [v if np.isfinite(v) else None for v in snap["raw_mean"]]
    payload = dict(frames=frames, window=profile.window, bins=profile.bins.count,
                   value=value_label, unit=value_unit, by=class_label, shrinkage=profile.shrinkage)
    study = StudyResult(f'{value_label} by {class_label.lower()}',
                        artifacts=[Artifact('binned', payload, 'Rolling distribution')])
    run = StudyRun('Binned history', 'timeline', 'history', None, 'team', selected, len(selected), study,
                   scope_label=f'Team {team_id} · competition {competition_id}')
    return AnalysisReport([run], title='Binned aggregation explorer')


def binned_demo():
    """Illustrative fixed sequence with a 20-match rolling window, independent of library data."""
    totals = [6, 10, 4, 16, 8, 10, 20, 12, 7, 14, 10, 22, 9, 11, 5, 18, 13, 17, 6, 15, 9, 21, 12, 7]
    on_target = [1, 5, 0, 6, 3, None, 8, 5, 2, 5, 3, 9, 2, 4, 1, 6, 7, 5, 3, 4, 5, 7, 2, 3]
    history = pd.DataFrame(dict(event_id=range(1, len(totals)+2), competition_id=17, team_id=1,
        side=['home','away']*12+['home'], status=['finished']*24+['scheduled'],
        kickoff_at=pd.date_range('2023-01-01', periods=25, freq='7D', tz='UTC'),
        on_target=on_target+[None], total=totals+[None]))
    history.attrs['stat_columns'] = {
        col: dict(period='ALL', group_name=group, key=key, field='value', role='team')
        for col, group, key in [('on_target','Shots','shotsOnGoal'), ('total','Match overview','totalShotsOnGoal')]}
    profile = BinnedAggregate(Stat('ALL','Shots','shotsOnGoal'),
                              Stat('ALL','Match overview','totalShotsOnGoal'), QuantileBins(4,'window'))
    report = binned_explorer(history, profile, team_id=1, competition_id=17,
                             value_label='Shots on target', value_unit='shots', class_label='Total shots')
    report.studies[0].result.notes.append('Illustrative fixtures. Each frame is a pre-match snapshot. After match 20, the oldest match leaves as the next one enters.')
    return report


def render_binned(data):
    assets = Path(__file__).parent / 'templates' / 'assets'
    payload = escape(json.dumps(data, ensure_ascii=False, allow_nan=False), quote=True)
    return f"""<section class="binned-explorer" data-frames="{payload}">
<style>{(assets/'binned.css').read_text(encoding='utf-8')}</style>
<div class="bin-controls"><label>Aggregation <select class="bin-reducer">
<option value="mean">Mean</option><option value="median">Median</option>
<option value="count">Count</option><option value="sum">Sum</option></select></label>
<button class="bin-play" type="button">Play</button><button class="bin-back" type="button">Previous</button>
<button class="bin-next" type="button">Next</button><button class="bin-reset" type="button">Reset</button></div>
<label class="bin-scrub">Snapshot <input type="range" min="0" value="0" step="1"><output></output></label>
<p class="bin-window"></p><div class="bin-axis">Bin occupancy · matches</div><div class="bin-chart"></div>
<div class="bin-raw" hidden><div class="bin-axis bin-raw-label"></div><div class="bin-values bin-raw-values"></div></div>
<div class="bin-axis bin-metric"></div><div class="bin-values bin-selected"></div>
<p class="bin-boundaries"></p><p class="bin-detail" role="status"></p>
<script>{(assets/'binned.js').read_text(encoding='utf-8')}</script></section>"""
