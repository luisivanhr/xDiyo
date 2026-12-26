"""Native, fold-isolated adapter for the historical team-form classifiers."""

from contextlib import contextmanager
import os
from threading import RLock

import numpy as np
import pandas as pd

from .form_data import panel_for, partition, _matrix
from .form_history import batch_arrays, fit_scales, upload
from .team_form import STARTS


_CUDA_LOCK = RLock()


@contextmanager
def _cuda_session(device):
    """Use the research precision settings and restore the calling process."""
    with _CUDA_LOCK:
        old = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if old is None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            import torch
            with torch.cuda.device(device):
                enabled = torch.are_deterministic_algorithms_enabled()
                warn = torch.is_deterministic_algorithms_warn_only_enabled()
                backend = torch.backends.cuda.matmul
                precision = getattr(backend, "fp32_precision", None)
                previous = precision if precision is not None else backend.allow_tf32
                try:
                    torch.use_deterministic_algorithms(True)
                    if precision is not None:
                        backend.fp32_precision = "ieee"
                    else:
                        backend.allow_tf32 = False
                    yield torch
                finally:
                    if precision is not None:
                        backend.fp32_precision = previous
                    else:
                        backend.allow_tf32 = previous
                    torch.use_deterministic_algorithms(enabled, warn_only=warn)
        finally:
            if old is None:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


class TeamFormAdapter:
    """Fitted states contain CPU arrays. Only the active fold occupies the GPU."""

    def __init__(self, spec):
        self.spec = spec
        self.device = None

    def configure_device(self, requested):
        if not requested.startswith("cuda"):
            raise ValueError("This historical replay requires CUDA.")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install a CUDA-enabled PyTorch build in the Builder interpreter.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device available. Start Builder with a CUDA-enabled PyTorch interpreter.")
        index = torch.device(requested).index
        if index is None:
            index = torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device {index}.")
        self.device = f"cuda:{index}"
        return self.device

    def _context(self, context, *, fitting):
        descriptor = context.definitions.get("team_form")
        if not descriptor or context.definitions.get("architecture") != self.spec.key:
            raise ValueError("Prepare the matching team-form recipe before fitting or evaluating.")
        d = panel_for(descriptor)
        w = context.fold_metadata["window"]
        n = descriptor["population"]
        if not fitting and (descriptor != self.descriptor_ or w != self.window_):
            raise ValueError("The requested historical fold differs from the fitted fold.")
        tr, test = partition(d, w)
        rows = tr if fitting else test
        if (not np.array_equal(context.X.index, rows)
                or not np.array_equal(context.metadata.panel_row, rows)
                or not np.array_equal(context.metadata.event_id, d["event"][rows])
                or not np.array_equal(context.metadata.competition_id, d["competition"][rows])
                or not np.array_equal(context.metadata.season_id, d["season"][rows])):
            raise ValueError("Changed team-form fixture identity, order or split.")
        expected = _matrix(d, self.spec.key, n).iloc[rows]
        if not expected.equals(context.X):
            raise ValueError("The unscaled team-form fields were changed after preparation.")
        if fitting:
            result = np.sign(d["goals"][tr, 0] - d["goals"][tr, 1])
            if list(context.y.columns) != ["result"] or not np.array_equal(context.y.result, result):
                raise ValueError("Expected native home-result labels in the fitted prefix.")
        return d, descriptor, w, n, tr, test

    def fit(self, context):
        if self.device is None:
            self.configure_device("cuda")
        d, descriptor, w, n, train, test = self._context(context, fitting=True)
        key = self.spec.key
        scales = fit_scales(d, train, n)
        arrays = batch_arrays(d, train, scales, fitting=True)
        keep = np.flatnonzero(d["days"][train] <= d["days"][test].min() - 2)
        states, summaries, corrections = [], [], []
        with _cuda_session(self.device) as torch:
            from .form_training import fit_start

            x = upload(arrays, self.device)
            for seed in STARTS[:self.spec.starts]:
                models, info = fit_start(key, n, seed, x, keep, cuda_graphs=self.spec.cuda_graphs)
                states.append({k: {name: v.detach().cpu().numpy().copy()
                                   for name, v in m.state_dict().items()} for k, m in models.items()})
                summaries.append(info)
                del models
            if key in ("blend", "fitcus"):
                from .form_corrections import fit_corrections
                corrections = fit_corrections(self.spec, d, n, train, self.device, x)
            del x
            runtime = {"pytorch": str(torch.__version__), "gpu": torch.cuda.get_device_name(self.device)}
        self.states_, self.scales_, self.corrections_ = states, scales, corrections
        self.descriptor_, self.window_ = descriptor, w
        self.training_summary_ = {
            "architecture": self.spec.architecture, "seeds": list(STARTS[:self.spec.starts]),
            "cuda_graphs": self.spec.cuda_graphs,
            "window": w, "supervised_rows": len(train), "components": summaries,
            "continuation_rows": len(keep) if key in ("ext", "mask") else 0,
            "updates": 140 if key in ("ext", "mask") else 110, **runtime,
        }
        return self

    def predict(self, context):
        if not hasattr(self, "states_"):
            raise ValueError("Fit the historical model first.")
        d, _, _, n, train, rows = self._context(context, fitting=False)
        arrays = batch_arrays(d, rows, self.scales_, fitting=False)
        outputs = []
        if self.corrections_:
            from .form_signals import ledger
            t = ledger(d, n, train, rows)
        with _cuda_session(self.device) as torch, torch.no_grad():
            from .form_network import FormNet, probabilities

            x = upload(arrays, self.device)
            for seed, state in zip(STARTS[:self.spec.starts], self.states_, strict=True):
                models = {}
                for name, saved in state.items():
                    model = FormNet(seed, n, self.spec.key, name, self.device)
                    model.load_state_dict({k: torch.as_tensor(v) for k, v in saved.items()})
                    models[name] = model.eval()
                p = probabilities(models, x)
                if self.spec.key in ("blend", "fitcus"):
                    from .form_corrections import adjust
                    p = adjust(self.spec, self.corrections_[len(outputs)], d, t, n, seed, p, x)
                outputs.append(p.cpu().numpy())
        p = np.mean(outputs, axis=0)
        if not np.isfinite(p).all() or p.min() < 0 or not np.allclose(p.sum(1), 1, atol=1e-10, rtol=0):
            raise ArithmeticError("Invalid H/D/A probabilities.")
        classes = np.array([1, 0, -1])
        columns = pd.MultiIndex.from_product([["result"], classes], names=["target", "class"])
        return {
            "predict": pd.DataFrame({"result": classes[p.argmax(1)]}, index=context.X.index),
            "predict_proba": pd.DataFrame(p, index=context.X.index, columns=columns),
        }
