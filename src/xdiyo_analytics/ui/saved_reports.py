"""Small, single-selection cache for the local builder. No experiment jobs."""
import json
import threading
from uuid import uuid4

from ..reporting.saved import load_saved_results, report_config


def saved_runs(workspace):
    runs = []
    for path in sorted((workspace / "experiments").glob("*/runs/*/run.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if (isinstance(record, dict) and record.get("status") == "complete"
                and record.get("run_id") == path.parent.name):
            runs.append(dict(path=path.parent.relative_to(workspace).as_posix(), name=record.get("name"),
                             id=record["run_id"], role=record.get("role", "final")))
    return runs


class ReportSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.token = None

    def prepare(self, inputs, config):
        with self.lock:
            saved = load_saved_results(inputs, preset=config.get("preset", "saved"))
            if config.get("analysis"):
                saved = saved.analyze(config["analysis"])
            self.saved = saved
            self.token = uuid4().hex
            return dict(token=self.token, tables=list(saved.tables),
                        blocks=[b["id"] for b in saved.blocks], title=saved.title)

    def render(self, token, config):
        with self.lock:
            if not token or self.token != token:
                raise ValueError("Selection expired. Reload the saved results.")
            return self.saved.report(report_config(config)).to_html()
