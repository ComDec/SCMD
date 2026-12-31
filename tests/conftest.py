# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared numerical fixtures and source-tree subprocess imports."""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def subprocess_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"), prepend=os.pathsep)


@pytest.fixture
def reference():
    """Load frozen numerical reference data."""

    def load(name):
        return json.loads((ROOT / "tests" / "data" / f"{name}.json").read_text())

    return load


@pytest.fixture
def metric(record_property):
    def record(name, value):
        record_property(name, float(value))
        return float(value)

    return record
