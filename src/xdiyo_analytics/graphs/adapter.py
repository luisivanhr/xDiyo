"""Native training adapter, bounded iteration backend and exact-cutoff exports."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from .config import CLASS_ORDER, MATCH_KEYS
from .preprocessing import GraphPreprocessor
from .store import _ids, _times
from .streaming import GroupPlan, PreparedGroups, release_temporary_frames
from .spatial import validate_grid_contract
from .profiling import phase, timed
from .execution import configured_execution, prepare_determinism
from ..training.control import TrainingControl, run_iterations


def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError("TemporalGraphAdapter requires the optional xdiyo-analytics[graphs] extra.") from exc


@contextmanager
def torch_threads(count):
    torch = _torch()
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(count)
        yield
    finally:
        torch.set_num_threads(old)


@contextmanager
def inference_mode(model):
    """Inspection preserves the caller's module mode, even after an error."""
    was_training = model.training
    try:
        model.eval()
        with _torch().no_grad():
            yield
    finally:
        model.train(was_training)


class TemporalGraphAdapter:
    supports_sample_weight = True

    def __init__(self, config, event_store, *, control=None, device="cpu", inner_threads=1,
                 research_training=None, research_execution=None):
        validate_grid_contract(event_store, config.heatmaps)
        self.config, self.event_store = config, event_store
        self.control = control or TrainingControl()
        self.device, self.inner_threads = device, inner_threads
        self.research_training, self.research_execution = research_training, research_execution

    def _make_backend(self, seed):
        policy = getattr(self, "input_cache_policy", None)
        if self.research_training is None:
            if self.research_execution is not None:
                raise ValueError('Research execution requires an explicit retained training contract.')
            return _Backend(self.config,self.event_store,seed,self.device,policy)
        from .research_training import RetainedGATBackend, RetainedGATTraining
        if not isinstance(self.research_training, RetainedGATTraining):
            raise TypeError('research_training must be RetainedGATTraining.')
        self.research_training.validate_control(self.control)
        if self.research_execution is not None:
            from .research_execution import AcceleratedRetainedGATBackend
            return AcceleratedRetainedGATBackend(self.config,self.event_store,seed,self.device,policy,
                training=self.research_training,execution=self.research_execution)
        return RetainedGATBackend(self.config,self.event_store,seed,self.device,policy,training=self.research_training)

    def configure_input_cache(self, max_bytes=0, headroom_bytes=1073741824, *, admission='lru'):
        from ..training.residency import InputCachePolicy
        self.input_cache_policy = InputCachePolicy(max_bytes, headroom_bytes, admission)

    def configure_device(self, requested):
        torch = _torch()
        if requested == "auto":
            requested = "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested == "cuda":
            requested = "cuda:0"
        device = torch.device(requested)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Only CPU and CUDA devices are supported.")
        if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
            raise ValueError("Requested CUDA device is unavailable.")
        self.device = str(device)
        return self.device

    def configure_threads(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("inner_threads must be a positive integer.")
        self.inner_threads = count

    def fit_resumable(self, context, *, control, checkpoint, save_checkpoint):
        from ..training.native_resume import resume_session
        with resume_session(self, checkpoint, save_checkpoint):
            self.fit_controlled(context, control)

    def finalize_training(self, *, mode='retain', checkpoint=None):
        from ..training.native_resume import finalize_training
        finalize_training(self, mode=mode, checkpoint=checkpoint)

    def fit(self, context):
        self.fit_controlled(context, self.control)

    def fit_controlled(self, context, control):
        from ..training.native_resume import run_adapter_iterations
        validate_grid_contract(self.event_store, self.config.heatmaps)
        self.configure_device(self.device)
        prepare_determinism(self.config, self.device)
        self.configure_threads(self.inner_threads)
        self.control = control or self.control
        created=[]
        def factory(seed):
            backend=self._make_backend(seed)
            if self.research_execution is not None:created.append(backend)
            return backend
        try:
            with torch_threads(self.inner_threads):
                self.backend_, self.training_history_, self.training_summary_ = run_adapter_iterations(self,
                    factory, context, self.control)
        finally:
            for backend in created:backend.close()
        if self.research_execution is not None:
            self.training_summary_['research_execution_diagnostics'] = dict(
                profile=self.research_execution.profile,
                post_update_training_replay=not self.research_execution.omit_diagnostic_replay,
                replay_only_failure_check=not self.research_execution.omit_diagnostic_replay,
                input_budget='one owner including indices and live transfers')
        self.training_summary_.update(
            fitting_boundary=self.backend_.fitting_boundary.isoformat(),
            trained_through=self.backend_.trained_through.isoformat(),
            model_version=self.backend_.model_version,
            event_store_version=self.event_store.version,
            forecast_policy=self.config.forecast_policy,
            timezone=self.config.timezone)
        if self.config.deterministic:
            self.training_summary_['deterministic'] = True

    def predict(self, context):
        with torch_threads(self.inner_threads):
            return self.backend_.predict(context)

    def encode_teams(self, queries):
        """queries: team_id and timezone-aware issuance_at; preserve index/order."""
        with torch_threads(self.inner_threads):
            return self.backend_.encode_teams(queries)

    def predict_statistics(self, context):
        with torch_threads(self.inner_threads):
            return self.backend_.predict_statistics(context)

    def predict_goals(self, context):
        """Separate marginal goal rates, with the same public prediction boundary."""
        with torch_threads(self.inner_threads):
            return self.backend_.predict_goals(context)

    def attention_weights(self, queries):
        from .inspection import attention_weights
        return attention_weights(self, queries)

    def attach_event_store(self, event_store):
        """Explicit replacement for later observations; trained parameters stay frozen.

        Existing source events/memberships must be preserved. New fixtures and
        new historical evidence may be added, but revised source data requires
        a new fitting run instead of silently changing artifact provenance.
        """
        validate_grid_contract(event_store, self.config.heatmaps)
        compatibility = getattr(self.backend_, 'compatibility', None)
        if compatibility is not None:
            from .compatibility import RESEARCH_IDENTITY
            if (compatibility.identity_schema == RESEARCH_IDENTITY and
                    compatibility.origin_graph_sha256 is None and self.config.statistics and
                    any('available_at::'+col in event_store._history for col in self.config.statistics)):
                raise ValueError('Imported research statistics require a frozen-source record before adding release columns.')
        old = self.event_store
        for before, after, keys in (
            (old.history, event_store.history, [*MATCH_KEYS, "side"]),
            (old.team_seasons, event_store.team_seasons, ["team_id", "competition_id", "season_id"]),
        ):
            left = before.set_index(keys)
            right = after.set_index(keys)
            try:
                pd.testing.assert_frame_equal(left.reset_index(), right.loc[left.index, left.columns].reset_index(),
                                              check_dtype=False, check_like=True, check_exact=True)
            except (KeyError, AssertionError) as exc:
                raise ValueError("Replacement store must preserve existing evidence.") from exc
        if self.config.forecast_policy == "by_round":
            before = old.issue_times(old.schedule, self.config)
            after = event_store.issue_times(old.schedule, self.config)
            if not before.equals(after):
                raise ValueError("Replacement store changes frozen round anchors.")
        candidate = GraphPreprocessor.from_state(self.config, self.backend_.preprocessor.state())
        candidate.bind_context(event_store)
        self.event_store = event_store
        self.backend_.store = event_store
        self.backend_.preprocessor = candidate


class _Backend:
    supports_sample_weight = True

    def __init__(self, config, store, seed, device, input_cache_policy=None, *, preprocessor_state=None):
        self.input_cache_policy = input_cache_policy
        self.config, self.store, self.seed, self.device = config, store, seed, device
        self.frozen_preprocessor_state = deepcopy(preprocessor_state)

    def _validate(self, context, fitting=False):
        if context.layout != "match" or not context.X.index.equals(context.metadata.index) or not context.X.index.is_unique:
            raise ValueError("Graph contexts require match layout and unique aligned row indices.")
        if context.metadata.duplicated(list(MATCH_KEYS)).any():
            raise ValueError("Context contains repeated fixture identities.")
        _ids(context.metadata, (*MATCH_KEYS, "home_id", "away_id"))
        if context.metadata.home_id.eq(context.metadata.away_id).any():
            raise ValueError("A fixture needs different teams.")
        issue = self.store.issue_times(context.metadata, self.config)
        self.store.assert_targets_unobserved(context.metadata, issue, self.config)
        if fitting:
            if context.y.shape[1] != 1 or not context.y.index.equals(context.X.index):
                raise ValueError("Fitting requires one aligned home/draw/away target.")
            labels = context.y.iloc[:, 0]
            classes = CLASS_ORDER
            if labels.map(lambda x: isinstance(x, (bool, np.bool_))).any() or not labels.isin(classes).all():
                raise ValueError("Target labels must use native home-perspective 1/0/-1.")
            if hasattr(self, 'output_classes') and classes != self.output_classes:
                raise ValueError('Fitting and validation must use the same outcome label encoding.')
        if self.config.fixture_features:
            if not set(self.config.fixture_features) <= set(context.X):
                raise ValueError("Selected fixture features are absent from X.")
            # This is a cutoff declaration for externally constructed features,
            # not publication/release infrastructure.
            if "feature_cutoff_at" not in context.metadata:
                raise ValueError("Explicit fixture features require feature_cutoff_at declarations.")
            supplied = _times(context.metadata.feature_cutoff_at)
            expected = pd.Series([self.config.history_cutoff(t) for t in issue], index=issue.index)
            if not np.array_equal(supplied, expected):
                raise ValueError("Fixture features must use the same previous-day cutoff as graph inputs.")
        return issue

    def _plan(self, context):
        return GroupPlan(self.store, self.config, context, self._validate(context))

    def _stream(self, context, *, reconstruction_targets=False):
        return PreparedGroups(self._plan(context), self.preprocessor, self.device, self.input_cache_policy,
                              reconstruction_targets=reconstruction_targets)

    def _replay(self, groups):
        if self.config.boundary_memory is None or not len(groups):
            return None
        from .memory import BoundaryReplay
        return BoundaryReplay(self, groups.plan.descriptors[-1][0])

    @contextmanager
    def _group_lease(self, groups, index, replay=None):
        if replay is not None:
            # Learned carry is rebuilt per pass and never enters an input cache.
            with replay.lease(groups, index) as group:
                yield group, groups.reconstruction_targets
        elif type(groups) is PreparedGroups:
            with groups.lease(index) as group:
                yield group, groups.reconstruction_targets
        else:
            yield groups[index], False

    @configured_execution
    @release_temporary_frames
    def initialize(self, context):
        torch = _torch()
        from .network import TemporalNetwork
        self._validate(context, fitting=True)
        if len(context.X) == 0:
            raise ValueError("Fitting population cannot be empty.")
        self.target_name = context.y.columns[0]
        self.output_classes = CLASS_ORDER
        self.fitting_boundary = self.store.label_availability(context.metadata, self.config).max()
        self.trained_through = self.fitting_boundary
        if context.validation is not None:
            validation_issue = self._validate(context.validation, fitting=True)
            bound = min((self.config.history_cutoff(t) for t in validation_issue), default=self.fitting_boundary)
            if len(validation_issue) == 0 or bound < self.fitting_boundary or (self.config.forecast_policy == 'actual_playing_date_v1' and bound == self.fitting_boundary):
                raise ValueError("Fitting labels must be known before validation issuance.")
            self.trained_through = max(self.trained_through,
                self.store.label_availability(context.validation.metadata, self.config).max())
        plan = self._plan(context)
        numeric, leagues = plan.fitting_inputs()
        largest = max(self.config.history_cutoff(time) for time, _ in plan.descriptors)
        fitting_history = self.store.eligible(largest, strict=True) if self.config.forecast_policy == 'actual_playing_date_v1' else self.store.eligible(largest)
        if self.config.temporal_mode == 'historical':
            latest_issue = max(time for time, _ in plan.descriptors)
            memberships = self.store._memberships
            leagues.update(memberships.loc[memberships.entry_at.le(latest_issue), 'competition_id'].tolist())
        self.preprocessor = (GraphPreprocessor(self.config).fit(
            fitting_history, (), context.metadata, numeric, extra_leagues=leagues, cutoff=largest)
            if self.frozen_preprocessor_state is None else
            GraphPreprocessor.from_state(self.config, self.frozen_preprocessor_state))
        del fitting_history
        # fork_rng avoids altering the caller's CPU random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.model = self._make_network().to(self.device)
        from .goal_network import optimizer_groups
        self.optimizer = torch.optim.AdamW(optimizer_groups(self.model, self.config), lr=self.config.learning_rate,
                                           weight_decay=self.config.weight_decay)
        del numeric
        self.train_groups = PreparedGroups(plan, self.preprocessor, self.device, self.input_cache_policy, reconstruction_targets=True)
        self.train_targets, self.train_weights = self._targets(context)
        self.validation_groups = None
        if context.validation is not None:
            self.validation_groups = self._stream(context.validation, reconstruction_targets=True)
            # Preserve eager input validation without retaining its tensors.
            for i in range(len(self.validation_groups)):
                self.validation_groups[i]
            self.validation_targets, self.validation_weights = self._targets(context.validation)
        if self.config.statistics_forecast is not None:
            from .supervision import initialize_statistics
            initialize_statistics(self, context)
        if self.config.goal_auxiliary is not None:
            from .goals import initialize_goals
            initialize_goals(self, context)
        self.refresh_version()

    def _make_network(self):
        from .network import TemporalNetwork
        return TemporalNetwork(self.config, len(self.preprocessor.leagues),
                               self.preprocessor.edge_dim, self.preprocessor.fixture_dim)

    def _targets(self, context):
        torch = _torch()
        y = torch.tensor([self.output_classes.index(x) for x in context.y.iloc[:, 0]], device=self.device)
        w = np.ones(len(y))
        if context.sample_weight is not None:
            if isinstance(context.sample_weight, (pd.Series, pd.DataFrame)) and not context.sample_weight.index.equals(context.X.index):
                raise ValueError("Observation weights must align with X.")
            w = np.asarray(context.sample_weight, dtype=float).reshape(-1)
        if len(w) != len(y) or not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
            raise ValueError("Observation weights must be finite, nonnegative and have positive total.")
        # Binary scaling is exact in float64 and leaves relative weights intact.
        # ldexp also handles subnormal maxima and avoids constructing 2**1024.
        # Bound the largest stored weight to [0.5, 1], before the float32 cast:
        # neither an overall tiny scale nor an overflowing raw sum can corrupt
        # the fitting/validation objective. Ordinary binary rescalings retain
        # the existing float32 reduction arithmetic.
        exponent = np.frexp(w.max())[1]
        scaled = np.ldexp(w, -int(exponent)).astype(np.float32)
        if ((w > 0) & (scaled == 0)).any():
            raise ValueError('Relative observation weights exceed the float32 dynamic range; positive weights would disappear.')
        return y, torch.tensor(scaled, device=self.device)

    def _group_loss(self, group, targets, weights, backward, total_weight=None, *, owned_targets=False):
        torch = _torch()
        positions, data, home, away, fixture = group
        reconstruction = self.config.heatmaps.encoder.reconstruction if self.config.heatmaps is not None else None
        with phase('forward'):
            if reconstruction is None:
                logits = self.model(data, home, away, fixture)
            else:
                logits, auxiliary = self.model(data, home, away, fixture, return_auxiliary=True, _validated_targets=owned_targets)
        ix = torch.as_tensor(positions, device=self.device)
        if total_weight is None:
            total_weight = weights.sum()
        group_weights = weights[ix]
        loss = (torch.nn.functional.cross_entropy(logits, targets[ix], reduction="none") * group_weights).sum()/total_weight
        if reconstruction is not None:
            part = auxiliary * (group_weights.sum()/total_weight)
            objective = loss + reconstruction.weight * part
        else:
            objective = loss
        if backward:
            with phase('backward'):
                objective.backward()
        # Detached scalar storage only; no graph/logits survive this helper.
        return (loss.detach(), part.detach()) if reconstruction is not None else (loss.detach(),)

    @release_temporary_frames
    @configured_execution
    def _loss(self, groups, targets, weights, backward=False):
        self._reconstruction_loss = 0.
        if self.config.goal_auxiliary is not None:
            from .goals import goal_loss
            return goal_loss(self, groups, targets, weights, backward)
        if self.config.statistics_forecast is not None:
            from .supervision import statistics_loss
            return statistics_loss(self, groups, targets, weights, backward)
        replay = self._replay(groups)
        total_weight = weights.sum()
        scalars = []
        for i in range(len(groups)):
            with self._group_lease(groups, i, replay) as (group, owned):
                scalars.extend(self._group_loss(group, targets, weights, backward, total_weight, owned_targets=owned))
                del group
        if not scalars:
            return 0.
        # One device-to-host transfer, then the *original* sequential Python
        # float accumulation. A device sum would change the reduction order.
        width = 2 if self.config.heatmaps is not None and self.config.heatmaps.encoder.reconstruction is not None else 1
        with phase('loss_transfer'):
            values = _torch().stack(scalars).cpu().tolist()
        value = 0.
        for i in range(0, len(values), width):
            value += values[i]
            if width == 2:
                self._reconstruction_loss += values[i+1]
        return value

    @configured_execution
    def step(self):
        torch = _torch()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        train_loss = self._loss(self.train_groups, self.train_targets, self.train_weights, True)
        penalty = self.config.prior_penalty * (self.model.league.weight.square().sum() + self.model.entry.weight.square().sum())
        penalty.backward()
        with phase('optimizer'):
            self.optimizer.step()
        values = {"train_loss": train_loss}
        if self.config.goal_auxiliary is not None:
            values.update(train_goal_loss=self._goal_loss, train_regularization=float(penalty.detach()),
                          train_objective=train_loss + self.config.goal_auxiliary.beta*self._goal_loss + float(penalty.detach()))
        if self.config.heatmaps is not None and self.config.heatmaps.encoder.reconstruction is not None:
            values['train_reconstruction_loss'] = self._reconstruction_loss
            values['train_objective'] = train_loss + self.config.heatmaps.encoder.reconstruction.weight*self._reconstruction_loss + float(penalty.detach())
        if self.config.statistics_forecast is not None:
            values['train_statistics_loss'] = self._statistics_loss
            values['train_objective'] = values.get('train_objective', train_loss + float(penalty.detach())) + self.config.statistics_forecast.weight*self._statistics_loss
        if self.validation_groups is not None:
            self.model.eval()
            with torch.no_grad():
                values["validation_loss"] = self._loss(self.validation_groups, self.validation_targets, self.validation_weights)
                if self.config.goal_auxiliary is not None:
                    current_penalty = float(self.config.prior_penalty * (self.model.league.weight.square().sum() + self.model.entry.weight.square().sum()))
                    values.update(validation_goal_loss=self._goal_loss, validation_regularization=current_penalty,
                        validation_objective=values['validation_loss']+self.config.goal_auxiliary.beta*self._goal_loss+current_penalty)
                if self.config.heatmaps is not None and self.config.heatmaps.encoder.reconstruction is not None:
                    values['validation_reconstruction_loss'] = self._reconstruction_loss
                    values['validation_objective'] = values['validation_loss'] + self.config.heatmaps.encoder.reconstruction.weight*self._reconstruction_loss
                if self.config.statistics_forecast is not None:
                    values['validation_statistics_loss'] = self._statistics_loss
                    values['validation_objective'] = values.get('validation_objective', values['validation_loss']) + self.config.statistics_forecast.weight*self._statistics_loss
        self.refresh_version()
        return values

    @configured_execution
    @timed('metric_replay')
    def checkpoint_metrics(self, monitor, values):
        if monitor not in ('train_loss', 'train_objective', 'train_reconstruction_loss', 'train_statistics_loss', 'train_goal_loss'):
            return values
        with inference_mode(self.model):
            loss = self._loss(self.train_groups, self.train_targets, self.train_weights)
            penalty = self.config.prior_penalty * (self.model.league.weight.square().sum() + self.model.entry.weight.square().sum())
        values = dict(values, train_loss=loss)
        if self.config.goal_auxiliary is not None:
            values.update(train_goal_loss=self._goal_loss, train_regularization=float(penalty),
                          train_objective=loss + self.config.goal_auxiliary.beta*self._goal_loss + float(penalty))
        if self.config.heatmaps is not None and self.config.heatmaps.encoder.reconstruction is not None:
            values.update(train_reconstruction_loss=self._reconstruction_loss,
                          train_objective=loss+self.config.heatmaps.encoder.reconstruction.weight*self._reconstruction_loss+float(penalty))
        if self.config.statistics_forecast is not None:
            values['train_statistics_loss'] = self._statistics_loss
            values['train_objective'] = loss + float(penalty) + self.config.statistics_forecast.weight*self._statistics_loss
            if self.config.heatmaps is not None and self.config.heatmaps.encoder.reconstruction is not None:
                values['train_objective'] += self.config.heatmaps.encoder.reconstruction.weight*self._reconstruction_loss
        return values

    @timed('fingerprint')
    def refresh_version(self):
        digest = sha256()
        for name, value in self.model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        digest.update(json.dumps(self.preprocessor.state(), sort_keys=True).encode())
        # A representation version includes decay, policy and architectural
        # settings as well as learned coordinates and preprocessing.
        if self.config.statistics_forecast is not None:
            digest.update(json.dumps(self.statistics_scale.state(), sort_keys=True).encode())
        from .compatibility import identity_config
        config_state = identity_config(self.config, getattr(self, "identity_schema", None))
        self.model_version = sha256((digest.hexdigest() + json.dumps(
            config_state, sort_keys=True)).encode()).hexdigest()

    def snapshot(self):
        return deepcopy(self.model.state_dict())

    def restore(self, state):
        self.model.load_state_dict(state)
        self.refresh_version()

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    def set_learning_rate(self, rate):
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def _boundary(self, issue):
        bound = min((self.config.history_cutoff(t) for t in issue), default=self.trained_through)
        if len(issue) and (bound < self.trained_through or (self.config.forecast_policy == 'actual_playing_date_v1' and bound == self.trained_through)):
            raise ValueError("Requested issuance precedes the fitted/validation-selection boundary.")

    @configured_execution
    @release_temporary_frames
    def predict_goals(self, context):
        if self.config.goal_auxiliary is None:
            raise ValueError('Goal predictions require goal_auxiliary enabled.')
        self._boundary(self._validate(context))
        output = np.empty((len(context.X), 2))
        with inference_mode(self.model):
            groups = self._stream(context)
            for i in range(len(groups)):
                with groups.lease(i) as group:
                    positions, data, home, away, fixture = group
                    _, rates = self.model(data, home, away, fixture, return_goals=True)
                    output[positions] = rates.cpu().numpy()
        return pd.DataFrame(output, index=context.X.index, columns=['lambda_home', 'lambda_away'])

    def _statistic_arrays(self, size):
        arrays = {}
        for t in self.config.statistics_forecast.targets:
            if t.family == 'quantile':
                from .extensions import quantile_column
                for q in t.quantiles: arrays[quantile_column(t, q)] = np.full(size, np.nan)
                continue
            fields = ['mean']
            if t.family != 'point': fields.append('std')
            if t.family == 'negative_binomial': fields.append('dispersion')
            if t.family == 'inflated_beta': fields += ['a', 'b', 'p_zero', 'p_one', 'p_interior', 'log_p_zero', 'log_p_one', 'log_p_interior']
            for field in fields: arrays[t.name+'::'+field] = np.full(size, np.nan)
        return arrays

    def _predict_group(self, group, output, statistics=None):
        positions, data, home, away, fixture = group
        if statistics is None:
            logits = self.model(data, home, away, fixture)
        else:
            logits, _, forecasts = self.model(data, home, away, fixture, return_statistics=True)
            for target, values in zip(self.config.statistics_forecast.targets, forecasts):
                if target.family == 'quantile':
                    from .extensions import quantile_column
                    quantiles = values['quantiles'].cpu().numpy() * (100 if target.proportion else 1)
                    for j, q in enumerate(target.quantiles): statistics[quantile_column(target, q)][positions] = quantiles[:, j]
                    continue
                values = dict(values)
                if 'log_mixture' in values:
                    logmix = values.pop('log_mixture')
                    values.update(zip(('log_p_zero','log_p_one','log_p_interior'), logmix.unbind(1)))
                    mixture = logmix.exp()
                    values.update(zip(('p_zero','p_one','p_interior'), mixture.unbind(1)))
                for field, value in values.items():
                    if value is not None:
                        factor = 100 if target.proportion and field in ('mean','std') else 1
                        statistics[target.name+'::'+field][positions] = value.cpu().numpy()*factor
        output[positions] = logits.softmax(-1).cpu().numpy()

    @configured_execution
    @release_temporary_frames
    def predict(self, context):
        torch = _torch()
        issue = self._validate(context)
        self._boundary(issue)
        output = np.empty((len(context.X), 3))
        statistics = self._statistic_arrays(len(context.X)) if self.config.statistics_forecast is not None else None
        with inference_mode(self.model):
            groups = self._stream(context)
            replay = self._replay(groups)
            for i in range(len(groups)):
                self._predict_group(replay.group(groups, i) if replay is not None else groups[i], output, statistics)
        columns = pd.MultiIndex.from_product([[self.target_name], self.output_classes], names=['target', 'class'])
        probabilities = pd.DataFrame(output, index=context.X.index, columns=columns)
        predicted = pd.DataFrame({self.target_name: [self.output_classes[i] for i in output.argmax(1)]}, index=context.X.index)
        result = {"predict_proba": probabilities, "predict": predicted}
        if statistics is not None:
            result['statistics'] = pd.DataFrame(statistics, index=context.X.index)
        return result

    def _encode_group(self, time, positions, queries, records, replay=None):
        teams = queries.iloc[positions].team_id.tolist()
        if replay is None:
            snap = self.store.snapshot(time, self.config, teams)
            data = self.preprocessor.native_tensors(snap, self.device, self.store)
        else:
            snap, data = replay.snapshot(time, teams)
        z = self.model.encode(data)
        priors = data.get('initial_state', self.model.prior(data['league'], data['entry']))
        lookup = {t: n for n, t in enumerate(snap.teams)}
        indices = _torch().as_tensor([lookup[t] for t in teams], dtype=_torch().long, device=z.device)
        z = z.index_select(0, indices).cpu().numpy()
        priors = priors.index_select(0, indices).cpu().numpy()
        for local, (pos, team) in enumerate(zip(positions, teams)):
            i = lookup[team]
            records[pos] = dict(team_id=team, issuance_at=time, history_cutoff=snap.cutoff,
                support=snap.support[i], gate=snap.gate[i], league=snap.league[i], entry=snap.entry[i],
                evidence=snap.evidence(team, self.config.layers), model_version=self.model_version,
                event_store_version=self.store.version, forecast_policy=self.config.forecast_policy,
                trained_through=self.trained_through,
                **{f"z_{j}": float(v) for j, v in enumerate(z[local])},
                **{f"prior_{j}": float(v) for j, v in enumerate(priors[local])})
            if replay is not None:
                records[pos].update(boundary_at=replay.start, evidence_scope='explicit_segment_edges',
                                    state_mode='detached_boundary_memory')
            elif self.config.temporal_mode != 'snapshot':
                records[pos].update(state_mode=self.config.temporal_mode,
                                    evidence_scope='historical_queries' if self.config.temporal_mode == 'historical' else 'snapshot_edges')

    @configured_execution
    @release_temporary_frames
    def encode_teams(self, queries):
        torch = _torch()
        if not queries.index.is_unique:
            raise ValueError("Queries require a unique index.")
        _ids(queries, ("team_id",))
        issue = _times(queries.issuance_at)
        self._boundary(issue)
        records = [None] * len(queries)
        with inference_mode(self.model):
            from .memory import BoundaryReplay
            replay = BoundaryReplay(self, issue.max()) if self.config.boundary_memory is not None and len(issue) else None
            for time, positions in issue.groupby(issue, sort=True).indices.items():
                self._encode_group(time, positions, queries, records, replay)
        frame = pd.DataFrame(records, index=queries.index)
        if len(frame):
            # Preserve IDs even when mixed with nullable context fields.
            frame["team_id"] = pd.array(queries.team_id.tolist(), dtype="UInt64")
            frame["league"] = pd.array([r["league"] for r in records], dtype="UInt64")
        return frame

    @configured_execution
    def predict_statistics(self, context):
        if self.config.statistics_forecast is None:
            raise ValueError('This model has no statistics forecast head.')
        return self.predict(context)['statistics']
