"""Loopback-only UI service. Reports reuse retained results; jobs call the library."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlparse
import uuid
import webbrowser

from .recipe import (catalog_for_ui, default_recipe, export_notebook, export_python,
                     prepare_recipe, predict_recipe, run_recipe, validate_recipe)
from .schema import stage_schema


def _result_report(result, recipe):
    """Refresh local badge presentation without fitting or changing saved results."""
    if recipe.get('kind') == 'staking_replay':
        return result
    from dataclasses import replace
    from ..reporting import TeamCatalog
    from ..experiments.legacy import StoredHTMLReport

    report = result.report
    if isinstance(report, StoredHTMLReport):
        # Legacy HTML is the retained document, not a regenerable report view.
        return report
    if recipe.get('team_badges'):
        path = Path(recipe['team_badges'])
        badges = TeamCatalog.from_json(path) if path.is_file() else TeamCatalog({})
    else:
        badges = TeamCatalog.builtin()
    specs = recipe.get('post_reporters', {})
    refreshed = []
    for study in report.studies:
        name = study.name.removeprefix('post/')
        enabled = specs.get(name, {}).get('params', {}).get('show_badges', True)
        artifacts = []
        for artifact in study.result.artifacts:
            if artifact.kind == 'match_results':
                teams = {}
                for key, entry in artifact.options.get('teams', {}).items():
                    _, badge, _ = badges.display(key, badges=enabled)
                    teams[key] = {**entry, 'badge': (badge or entry.get('badge')) if enabled else None}
                artifact = replace(artifact, options={**artifact.options, 'teams': teams})
            artifacts.append(artifact)
        refreshed.append(replace(study, result=replace(study.result, artifacts=artifacts)))
    return replace(report, studies=refreshed)


def render_result_report(result, recipe, *, spatial_transport=None):
    from ..experiments.legacy import StoredHTMLReport
    report = _result_report(result, recipe)
    if isinstance(report, StoredHTMLReport):
        return report.to_html()
    return report.to_html(spatial_transport=spatial_transport, renderers=getattr(result, '_renderers', None))


def _frame(frame, limit=40):
    # JSON decimal rendering must never round identity integers via a float cast.
    import pandas as pd
    def value(v):
        if v is None or v is pd.NA or v is pd.NaT:
            return None
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v) if abs(v) > 2**53 - 1 else v
        if isinstance(v, (str, bool)):
            return v
        if hasattr(v, 'item'):
            v = v.item()
        if isinstance(v, int):
            return str(v) if abs(v) > 2**53 - 1 else v
        if isinstance(v, float):
            import math
            return v if math.isfinite(v) else None
        return str(v)
    return {'columns': [str(c) for c in frame.columns],
            'rows': [[value(v) for v in row] for row in frame.head(limit).itertuples(index=False, name=None)],
            'count': len(frame)}


def _preparation_preview(prepared):
    """Actual assembled columns for inspection and reporter selection."""
    import pandas as pd

    history_inspection = prepared.dataset.definitions.get('history_inspection', {})
    result = {'features': _frame(prepared.dataset.X), 'labels': _frame(prepared.dataset.y),
            'spatial_features': sorted({s.get('family', name) for name,s in prepared.dataset.definitions.get('spatial_features', {}).items()}),
            'metadata': _frame(prepared.dataset.metadata),
            'classes': json.loads(prepared.dataset.y.stack().drop_duplicates().head(100).to_json(orient='values')),
            'weight_classes': json.loads(prepared.dataset.y.stack().drop_duplicates().to_json(orient='values')),
            'folds': [{'fold': i, 'train': len(f.train), 'test': len(f.test), 'score': len(f.score),
                       'description': _fold_description(prepared.dataset.metadata, f)}
                      for i, f in enumerate(prepared.split_plan.folds)]}
    if history_inspection:
        records, count = [], 0
        for name, inspections in history_inspection.items():
            for inspection in inspections:
                entries = inspection['records']
                count += len(entries)
                records.extend({'named_feature': name, **record} for record in entries[:max(0, 40 - len(records))])
        result['history_inspection'] = {**_frame(pd.DataFrame.from_records(records)), 'count': count}
    return result


def _fold_description(metadata, fold):
    """Human-readable population and season context for the fold picker."""
    if fold.metadata.get('description'):
        return str(fold.metadata['description'])
    train, test = metadata.iloc[fold.train], metadata.iloc[fold.test]
    parts = []
    league_column = 'source_league' if 'source_league' in metadata else 'competition_id'
    if league_column in test:
        leagues = test[league_column].dropna().unique()
        if len(leagues) == 1:
            parts.append(str(leagues[0]).replace('_', ' '))
        elif len(leagues):
            parts.append(f'{len(leagues)} leagues')
    season_column = next((c for c in ('experiment_season', 'source_season') if c in metadata), None)
    if season_column is not None:
        for title, rows in [('train', train), ('test', test)]:
            if 'kickoff_at' in rows:
                rows = rows.sort_values('kickoff_at', kind='stable')
            seasons = rows[season_column].dropna().astype(str).drop_duplicates().tolist()
            if seasons:
                label = ', '.join(s.replace('_', '/') for s in seasons) if season_column == 'source_season' else ', '.join(seasons)
                parts.append(f'{title} {label}')
    if fold.metadata.get('gap_unit') == 'rounds' and fold.metadata.get('gap') and 'round' in test:
        import pandas as pd
        rounds = pd.to_numeric(test['round'], errors='coerce').dropna()
        if len(rounds):
            parts.append(f'test rounds {rounds.min():g}–{rounds.max():g}')
    return ' · '.join(parts)


class BuilderState:
    def __init__(self, workspace, catalog, *, retention_bytes=None):
        if retention_bytes is not None and (isinstance(retention_bytes, bool) or not isinstance(retention_bytes, int) or retention_bytes < 0):
            raise ValueError("retention_bytes must be None or a nonnegative integer.")
        self.retention_bytes = retention_bytes
        self._retention_lock = threading.RLock()
        self.workspace = Path(workspace).resolve()
        self.catalog = catalog
        self.token = secrets.token_urlsafe(32)
        self.jobs = {}
        from .saved_reports import ReportSession
        self.saved_reports = ReportSession()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='football-ui')
        self.recipes = self.workspace / 'experiments' / '_recipes'
        self.discovery_cache = {}
        self.base_url = ''
        from ..reporting.spatial_live import SpatialStore
        self.spatial = SpatialStore(self.workspace / "experiments" / "_ui_spatial" / self.token if retention_bytes is not None else None)

    def resolve(self, path):
        path = Path(path)
        return path.resolve() if path.is_absolute() else (self.workspace / path).resolve()

    def recipe_paths(self, recipe):
        recipe = validate_recipe(recipe)
        if recipe.get('kind') == 'staking_replay':
            params = recipe['replay']['params']
            inputs = [params] + [v['params']['initial_scale']['params'] for v in params['variants'].values()
                                  if v['params'].get('initial_scale')]
            for source in inputs:
                for key in ('forecasts_path','outcomes_path'):
                    if source.get(key) and not str(source[key]).startswith('example:'):
                        source[key] = str(self.resolve(source[key]))
            return recipe
        # Resolve known paths without chdir (which would affect notebook threads).
        recipe['data']['data_root'] = str(self.resolve(recipe['data']['data_root']))
        recipe['output_dir'] = str(self.resolve(recipe.get('output_dir', 'experiments')))
        if recipe.get('statistics_overlay'):
            selection = recipe['statistics_overlay']
            selection['manifest_path'] = str(self.resolve(selection['manifest_path']))
        if recipe.get('data_selection'):
            recipe['data_selection']['root'] = str(self.resolve(recipe['data_selection']['root']))
        if recipe.get('team_badges'):
            recipe['team_badges'] = str(self.resolve(recipe['team_badges']))
        if recipe['data'].get('record_dir'):
            recipe['data']['record_dir'] = str(self.resolve(recipe['data']['record_dir']))
        if recipe.get('prediction', {}).get('model_path'):
            recipe['prediction']['model_path'] = str(self.resolve(recipe['prediction']['model_path']))
        def paths(value):
            if isinstance(value, list):
                return [paths(v) for v in value]
            if isinstance(value, dict):
                value = {k: paths(v) for k, v in value.items()}
                if value.get('component', '').startswith('input.') and value.get('params', {}).get('path'):
                    value['params']['path'] = str(self.resolve(value['params']['path']))
                if value.get('component') == 'input.OddsSeries':
                    for name in ('snapshot','crosswalk'):
                        if value.get('params',{}).get(name):
                            value['params'][name] = str(self.resolve(value['params'][name]))
            return value
        return paths(recipe)

    def start(self, action, recipe):
        job_id = str(uuid.uuid4())
        job = {'id': job_id, 'action': action, 'status': 'queued', 'message': 'Waiting for the current job', 'recipe': self.recipe_paths(recipe)}
        if self.catalog.replay_only(job['recipe'].get('model')):
            job['replay_only'] = True
        self.jobs[job_id] = job
        def work():
            job.update(status='running', message={'prepare': 'Loading histories and preparing features and folds',
                       'run': 'Preparing, fitting and generating reports', 'predict': 'Loading saved model and aligning fixtures'}[action])
            try:
                if job['recipe'].get('kind') == 'staking_replay':
                    if action != 'run':
                        raise ValueError('Choose Run replay for an offline staking recipe.')
                    job['message'] = 'Replaying archived offers and released outcomes'
                    job['object'] = run_recipe(job['recipe'],catalog=self.catalog)
                    self._report(job)
                elif action == 'prepare':
                    result = prepare_recipe(job['recipe'], catalog=self.catalog)
                    job['object'] = result
                    job['preview'] = _preparation_preview(result)
                elif action == 'run':
                    previous = next((j.get('object') for j in reversed(list(self.jobs.values()))
                                     if j['action'] == 'prepare' and j['status'] == 'complete' and j['recipe'] == job['recipe']), None)
                    result = run_recipe(job['recipe'], prepared=previous, catalog=self.catalog)
                    job['object'] = result
                    self._report(job)
                    job['path'] = str(result.path)
                    job['reused'] = result.reused
                    job['preview'] = _preparation_preview(result.prepared)
                else:
                    dataset, predictions = predict_recipe(job['recipe'], catalog=self.catalog)
                    job['object'] = (dataset, predictions)
                    job['preview'] = {'metadata': _frame(dataset.metadata), **{k: _frame(v) for k, v in predictions.items()}}
                job.update(status='complete', message='Completed')
                result = previous = None
                self._trim_results()
            except Exception as exc:
                job.update(status='failed', message=f'{type(exc).__name__}: {exc}')
        job['future'] = self.executor.submit(work)
        return {'id': job_id}

    def _object(self, job):
        # Hold a strong reference before eviction can remove the dictionary entry.
        # Verified disk loading can proceed outside the lock.
        with self._retention_lock:
            result, retained = job.get('object'), job.get('_retained')
        if result is not None:
            return result
        if retained is not None:
            return retained.load()
        raise KeyError('object')

    def _report(self, job):
        # HTML publication/selection and eviction share the same lifetime lock.
        with self._retention_lock:
            return self._report_locked(job)

    def _report_locked(self, job):
        from .retention import digest
        result = self._object(job)
        report = _result_report(result, job['recipe'])
        try:
            key = None if getattr(result, '_renderers', None) else digest((report, self.base_url, self.token))
        except TypeError:
            key = None  # Custom renderers/artifacts retain eager validation.
        if key is None or key != job.get('_html_key') or ('html' not in job and '_document' not in job):
            # Rendering is still the completion validation, using exactly the
            # same badge refresh and spatial transport as the served document.
            from ..experiments.legacy import StoredHTMLReport
            document = (report.to_html() if isinstance(report, StoredHTMLReport) else
                        report.to_html(spatial_transport=self.spatial_transport(), renderers=getattr(result, '_renderers', None)))
            job['_html_key'] = key
            if '_retained' in job:
                from .retention import RetainedDocument
                try:
                    retained_document = RetainedDocument(self.workspace / 'experiments' / '_ui_reports' / self.token / (uuid.uuid4().hex + '.html'), document)
                except Exception as error:
                    job['html'] = document
                    job['retention'] = 'pinned: report retention failed: ' + str(error)
                else:
                    job['_document'] = retained_document
                    job.pop('html', None)
            else:
                job['html'] = document
        return job['html'] if 'html' in job else job['_document'].read()

    def _trim_results(self):
        if self.retention_bytes is None:
            return
        from .retention import payload_bytes, RetainedResult, RetainedDocument
        with self._retention_lock:
            jobs = list(self.jobs.values())
            total = sum(payload_bytes(j.get('object')) + payload_bytes(j.get('html', '')) for j in jobs)
            for job in jobs:
                if total <= self.retention_bytes:
                    break
                if job['status'] != 'complete' or job['action'] != 'run' or job.get('object') is None:
                    continue
                result = job['object']
                try:
                    retained = RetainedResult(result, job['recipe'])
                    document = (RetainedDocument(self.workspace / 'experiments' / '_ui_reports' / self.token / (uuid.uuid4().hex + '.html'), job['html'])
                                if 'html' in job else None)
                except Exception as error:
                    # Optional retention is one transaction. A completed fit and
                    # all in-memory payloads survive any spool/verification error.
                    job['retention'] = 'pinned: ' + str(error)
                    continue
                if document is not None:
                    job['_document'] = document
                    total -= payload_bytes(job.pop('html'))
                total -= payload_bytes(result)
                job['_retained'] = retained
                job.pop('object')
                job['retention'] = 'reloaded on demand'
            self.retained_payload_bytes = max(0, total)

    def dispatch(self, route, request):
        if route == 'saved-runs':
            from .saved_reports import saved_runs
            return saved_runs(self.workspace)
        if route in ('saved-open', 'saved-config', 'saved-render'):
            from ..reporting.saved import report_config
            config = report_config(request.get("config"))
            if route == 'saved-config':
                return config
            if route == 'saved-open':
                return self.saved_reports.prepare([self.resolve(p) for p in request['inputs']], config)
            return self.saved_reports.render(request['token'], config)
        if route == 'staking-examples':
            from .staking_examples import examples
            return examples()
        if route in ('native-discover','native-select','native-preflight'):
            from ..data import NativeLibrary
            library = NativeLibrary(self.resolve(request['root']))
            query = request.get('query',{})
            if route == 'native-discover':return {'entities':library.discover(request.get('kind','publications'),**query)}
            if route == 'native-select':return library.select(**query)
            return library.preflight(query=query,**request.get('options',{}))
        from ..data import inspect_season, list_stat_bundles
        if route == 'catalog':
            from .inventory import inventory
            return {'components': self.catalog.schema(), 'stages': stage_schema(),
                    'recipe': default_recipe(str(self.workspace / 'data/xDiyo_data')),
                    'bundles': list_stat_bundles(), 'metrics': inventory()['metrics']}
        if route == 'odds-discover':
            from ..odds.crosswalk import read_manifest
            from ..odds.database import current_database
            result = {'odds_crosswalks': []}
            root = self.workspace/'data/odds'
            try:
                current = read_manifest(current_database(root))
            except ValueError:
                return result
            for path in sorted(root.glob('*/*/manifest.json')):
                record = json.loads(path.read_text(encoding='utf-8'))
                if record.get('crosswalk_version') and record.get('snapshot') == current['snapshot']:
                    read_manifest(path.parent, crosswalk=True)
                    count=record['status_counts'].get('matched',0)
                    label = f"Fixture mapping · {count:,} matched"
                    result['odds_crosswalks'].append({'value': str(path.parent), 'label': label, 'matched':count,
                        'updated':path.stat().st_mtime_ns})
            result['odds_crosswalks'].sort(key=lambda item:(item['matched'],item['updated']),reverse=True)
            return result
        if route == 'odds-crosswalk':
            from ..odds.crosswalk import native_fixture_metadata, build_fixture_crosswalk, save_crosswalk, load_mapping_rules
            from ..odds.database import current_database
            from ..odds.workbook import _hash
            import pandas as pd
            snapshot = current_database(self.resolve(request.get('snapshot') or 'data/odds'))
            if request.get('snapshot_hash') is not None and _hash(snapshot/'manifest.json') != request['snapshot_hash']:
                raise ValueError('snapshot manifest changed since it was pinned')
            seasons = request['seasons']
            leagues = request.get('leagues')
            aliases, overrides = load_mapping_rules(self.workspace/'data/odds')
            if request.get('aliases'):
                table = pd.read_csv(self.resolve(request['aliases']), dtype=str)
                if table.duplicated(['source_league','vendor_team']).any():
                    raise ValueError('Team alias keys must be unique')
                aliases.update({(r.source_league,r.vendor_team):r.native_team_id for r in table.itertuples()})
            native = native_fixture_metadata(self.resolve(request['root']), seasons=seasons, leagues=leagues)
            frame = build_fixture_crosswalk(snapshot, native, seasons=seasons, leagues=leagues,
                    team_aliases=aliases, fixture_overrides=overrides,
                    date_tolerance_days=request.get('date_tolerance_days',0))
            path = save_crosswalk(frame, snapshot=snapshot, output_root=self.workspace/'data/odds/mappings')
            return {'path':str(path), 'status_counts':frame.status.value_counts().to_dict(),
                    'review_path':str(path/'fixtures.parquet')}
        if route == 'named-choices':
            from ..data.catalogue import resolve_selection
            data = resolve_selection(self.resolve(request['root']), request['selection'])
            frame = data.matches
            identities = [] if data.statistics is None else data.statistics[['period','group_name','key']].drop_duplicates().to_dict('records')
            teams = {}
            for side in ('home','away'):
                teams.update({str(i):str(n) for i,n in frame[[side+'_id',side+'_name']].drop_duplicates().itertuples(index=False,name=None)})
            return {'stats':identities, 'teams':[{'value':k,'label':v} for k,v in sorted(teams.items(),key=lambda x:x[1])],
                    'rounds':sorted(frame['round'].dropna().unique().tolist(),key=str), 'publications':[],
                    'selection_fingerprint':data.provenance['data_selection']['fingerprint']}
        if route == 'named-datasets':
            from ..data.catalogue import list_datasets
            return list_datasets(self.resolve(request['root']))
        if route == 'named-selection':
            from ..data.catalogue import select_data, inspect_coverage
            from collections import Counter
            selection=select_data(self.resolve(request['root']), **request['options'])
            return dict(selection_json=json.dumps(selection,ensure_ascii=False),fingerprint=selection['fingerprint'],
                        classification=selection['classification'],targets=len(selection['target_ids']),history=len(selection['history_ids']),
                        exclusions=dict(Counter(r['reason'] for r in selection['exclusions'])),assumptions=selection['assumptions'],
                        coverage={n:inspect_coverage(self.resolve(request['root']),n,v) for n,v in selection['snapshots'].items()})
        if route == 'discover':
            root = self.resolve(request['root'])
            if not root.is_dir():
                raise ValueError(f'Data folder does not exist: {root}')
            publications = []
            for path in sorted(root.glob('*.manifest.json')):
                stem = path.name.removesuffix('.manifest.json')
                parts = stem.rsplit('_', 2)
                if len(parts) == 3:
                    publication = json.loads(path.read_text(encoding='utf-8'))
                    info = publication.get('native_integration', {})
                    entry = {'stem': stem, 'league': parts[0], 'season': '_'.join(parts[1:])}
                    if info:
                        entry.update(league_label=info['competition']['name'], season_label=info['season']['name'],
                                     native_identity=info['season'], rules=info['rules'])
                    from ..data._source import _open_source
                    from ..data.season_convention import season_pair
                    if publication.get("manifest"):
                        scope = _open_source(root, stem).manifest["scope"]
                        entry["experiment_season"] = season_pair(scope["season_start"], scope["season_end"])
                    publications.append(entry)
            return {'publications': publications}
        if route == 'choices':
            from ..data._source import _open_source
            import pandas as pd
            root = self.resolve(request['root'])
            publications = self.dispatch('discover', request)['publications']
            selected = [p for p in publications if p['season'] in request.get('seasons', [])
                        and (request.get('leagues') is None or p['league'] in request['leagues'])]
            identities, teams, rounds = set(), {}, set()
            for publication in selected:
                stem = publication['stem']
                manifest = root / (stem + '.manifest.json')
                cache_key = (str(manifest), manifest.stat().st_mtime_ns)
                if cache_key not in self.discovery_cache:
                    source = _open_source(root, stem)
                    stats, names, round_values = [], {}, []
                    if 'statistics' in source.manifest['tables']:
                        frame = pd.read_parquet(source.table_path('statistics'), columns=['period', 'group_name', 'key'])
                        stats = list(frame.drop_duplicates().itertuples(index=False, name=None))
                    if 'matches' in source.manifest['tables']:
                        import pyarrow.parquet as pq
                        path = source.table_path('matches')
                        columns = pq.read_schema(path).names
                        use = [c for c in ('home_id','home_name','away_id','away_name','round') if c in columns]
                        frame = pd.read_parquet(path, columns=use)
                        for side in ('home', 'away'):
                            if {f'{side}_id',f'{side}_name'} <= set(frame):
                                names.update({str(i): str(n) for i,n in frame[[f'{side}_id',f'{side}_name']].dropna().drop_duplicates().itertuples(index=False,name=None)})
                        if 'round' in frame: round_values = frame['round'].dropna().unique().tolist()
                    names.update({k:v['name'] for k,v in source.manifest.get('native_integration', {}).get('teams', {}).items()})
                    self.discovery_cache[cache_key] = (stats, names, round_values)
                stats, names, round_values = self.discovery_cache[cache_key]
                identities.update(stats)
                teams.update(names)
                rounds.update(round_values)
            return {'stats': [dict(period=p,group_name=g,key=k) for p,g,k in sorted(identities)],
                    'teams': [{'value': k, 'label': v} for k,v in sorted(teams.items(),key=lambda x:x[1])],
                    'rounds': sorted(rounds, key=str), 'publications': selected}
        if route == 'inspect':
            from ..data._source import _open_source
            import pandas as pd
            root = self.resolve(request['root'])
            source = _open_source(root, request['stem'])
            overview = inspect_season(root, request['stem'])
            stats = []
            if 'statistics' in source.manifest['tables']:
                frame = pd.read_parquet(source.table_path('statistics'), columns=['period', 'group_name', 'key'])
                stats = frame.drop_duplicates().to_dict('records')
            overview = overview.reset_index()
            overview = overview.loc[overview['table'].isin(['matches','statistics','pregame','shots','team_seasons'])]
            return {'tables': _frame(overview[['table','rows','description']]), 'stats': stats}
        if route == 'refresh-data':
            from .refresh import refresh_recipe_data
            import uuid
            name = re.sub(r'[^A-Za-z0-9_-]+', '_', request['recipe']['name']).strip('_') or 'recipe'
            return refresh_recipe_data(request['recipe'],
                self.recipes / f'{name}_updated_{uuid.uuid4().hex[:10]}.json', workspace=self.workspace)
        if route == 'save':
            recipe = validate_recipe(request['recipe'])
            name = re.sub(r'[^A-Za-z0-9_-]+', '_', request.get('name') or recipe['name']).strip('_')
            if not name:
                raise ValueError('Choose a recipe file name.')
            self.recipes.mkdir(parents=True, exist_ok=True)
            path = self.recipes / (name + '.json')
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding='utf-8')
            temporary.replace(path)
            return {'path': str(path)}
        if route == 'recipes':
            recipes = []
            for p in sorted(self.recipes.glob('*.json')):
                saved = json.loads(p.read_text(encoding='utf-8'))
                row = {'file': p.name, 'name': saved['name']}
                if 'kind' in saved:
                    row['kind'] = saved['kind']
                recipes.append(row)
            return {'recipes': recipes}
        if route == 'open':
            name = request['file']
            if Path(name).name != name or not name.endswith('.json'):
                raise ValueError('Choose a saved recipe file.')
            return {'recipe': validate_recipe(json.loads((self.recipes / name).read_text(encoding='utf-8')))}
        if route == 'export':
            recipe = self.recipe_paths(request['recipe'])
            notebook = request.get('format') == 'notebook'
            return {'text': json.dumps(export_notebook(recipe), indent=2) if notebook else export_python(recipe),
                    'filename': 'football_experiment.ipynb' if notebook else 'football_experiment.py'}
        if route in ('prepare', 'run', 'predict'):
            return self.start(route, request['recipe'])
        if route == 'job':
            job = self.jobs[request['id']]
            return {k: v for k, v in job.items() if k not in ('object', 'recipe', 'future', 'html') and not k.startswith('_')}
        if route == 'report':
            job = self.jobs[request['id']]
            return {'html': self._report(job)}
        if route == 'spatial':
            return self.spatial.fetch(request)
        if route == 'runs':
            from ..experiments import ExperimentStore
            recipe = self.recipe_paths(request['recipe'])
            store = ExperimentStore(recipe['output_dir'], recipe['name'])
            return {'runs': [{'id': r['run_id'], 'name': r['name'], 'status': r['status']}
                             for r in store.read_runs(role='final') if r['status'] == 'complete']}
        if route == 'load_run':
            from ..experiments.football import FootballExperiment
            recipe = self.recipe_paths(request['recipe'])
            experiment = FootballExperiment(recipe['name'], output_dir=recipe['output_dir'])
            result = experiment.load(request['id'])
            return {'html': render_result_report(result, recipe, spatial_transport=self.spatial_transport())}
        if route == 'save_model':
            from ..training import save_model
            if self.jobs[request['id']].get('replay_only'):
                raise ValueError('Historical replay saves results and reports only.')
            result = self._object(self.jobs[request['id']])
            model = result.refit if request.get('refit') else result.training
            if model is None:
                raise ValueError('This run has no final refitted model.')
            path = self.resolve(request['path'])
            save_model(model, path, fold_id=request.get('fold_id'))
            return {'path': str(path)}
        raise ValueError(f'Unknown action: {route}')

    def spatial_transport(self):
        return {'register':self.spatial.register, 'url':self.base_url+'/api/spatial', 'token':self.token}


@dataclass
class BuilderHandle:
    server: object
    thread: object
    state: BuilderState

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}/#{self.state.token}'

    def show(self, height=850):
        from IPython.display import IFrame, display
        display(IFrame(self.url, width='100%', height=height))
        return self

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.state.executor.shutdown(wait=False, cancel_futures=True)
        self.state.spatial.data.clear()
        self.state.spatial.ids.clear()


def launch_ui(workspace='.', *, port=0, open_browser=True, catalog=None, retention_bytes=None):
    state = BuilderState(workspace, catalog or catalog_for_ui(), retention_bytes=retention_bytes)
    assets = Path(__file__).parent / 'static'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never log the access token or recipe contents.

        def respond(self, payload, status=200, content_type='application/json'):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if content_type == 'application/json' else payload
            self.send_response(status)
            self.send_header('Content-Type', content_type + ('; charset=utf-8' if content_type.startswith(('text/', 'application/json')) else ''))
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if urlparse(self.path).path == '/api/spatial' and self.headers.get('Origin') == 'null':
                self.send_header('Access-Control-Allow-Origin', 'null')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            name = urlparse(self.path).path.lstrip('/') or 'index.html'
            if name == 'binned-explorer':
                from ..reporting.binned import binned_demo
                return self.respond(binned_demo().to_html().encode(), content_type='text/html')
            if name == 'report.css':
                from ..reporting.viewer import CSS
                return self.respond(CSS.encode(), content_type='text/css')
            if name not in ('index.html', 'staking.html', 'staking.js', 'reports.html', 'reports.js', 'app.js', 'forms.js', 'feature-bundles.js', 'named-data.js', 'grid-fields.js', 'style.css'):
                return self.respond({'error': 'Not found'}, 404)
            self.respond((assets / name).read_bytes(), content_type=mimetypes.guess_type(name)[0] or 'text/plain')

        def do_OPTIONS(self):
            host = f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != host or self.headers.get('Origin') != 'null' or urlparse(self.path).path != '/api/spatial':
                return self.respond({'error':'Access denied'},403)
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin','null')
            self.send_header('Access-Control-Allow-Methods','POST')
            self.send_header('Access-Control-Allow-Headers','Content-Type, X-Builder-Token')
            self.end_headers()

        def do_POST(self):
            host = f'127.0.0.1:{self.server.server_port}'
            # Only the read-only spatial endpoint accepts the report iframe's
            # opaque origin; the builder token remains mandatory for every POST.
            spatial_frame = urlparse(self.path).path == '/api/spatial' and self.headers.get('Origin') == 'null'
            if self.headers.get('Host') != host or (self.headers.get('Origin', 'http://' + host) != 'http://' + host and not spatial_frame):
                return self.respond({'error': 'Use this local builder URL.'}, 403)
            if not secrets.compare_digest(self.headers.get('X-Builder-Token', ''), state.token):
                return self.respond({'error': 'Open the URL returned by launch_ui().' }, 403)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 0 or length > 10_000_000:
                    raise ValueError('Request exceeds 10 MB.')
                request = json.loads(self.rfile.read(length))
                route = urlparse(self.path).path.removeprefix('/api/')
                result = state.dispatch(route, request)
                if route == "saved-render":
                    return self.respond(result.encode("utf-8"), content_type="text/html")
                self.respond(result)
            except Exception as exc:
                self.respond({'error': f'{type(exc).__name__}: {exc}'}, 400)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    state.base_url = f'http://127.0.0.1:{server.server_port}'
    thread = threading.Thread(target=server.serve_forever, daemon=True, name='football-builder')
    handle = BuilderHandle(server, thread, state)
    thread.start()
    if open_browser:
        webbrowser.open(handle.url)
    return handle


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Open the local football experiment builder.')
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--retention-bytes', type=int, default=None, help='Optional completed-result payload budget; unset retains current behavior.')
    args = parser.parse_args()
    handle = launch_ui(args.workspace, port=args.port, open_browser=not args.no_browser, retention_bytes=args.retention_bytes)
    print(handle.url, flush=True)
    try:
        handle.thread.join()
    except KeyboardInterrupt:
        handle.close()


if __name__ == '__main__':
    main()
