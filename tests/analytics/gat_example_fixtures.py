"""Supply the study's declared time_B settings to purely synthetic research tests."""
from dataclasses import asdict
import json

import pytest


@pytest.fixture(autouse=True)
def synthetic_parent_protocol(tmp_path, monkeypatch):
    from gat_all_league import core as original
    from gat_rest_propagation import core as rest

    protocol = {"configurations": {"time_B": asdict(original.config("time_B"))}}
    folder = tmp_path / "synthetic_parent"
    folder.mkdir()
    (folder / "PROTOCOL.json").write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(rest, "PARENT", folder)
