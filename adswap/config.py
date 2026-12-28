"""Static inputs (for now): config/campaign.json and config/guidelines.json.

Later these will come from a prompt / form; the notebooks only ever call load_campaign() / load_guidelines(),
so swapping the source later does not change the notebooks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("ADSWAP_CONFIG", "config"))


def _read(name):
    p = CONFIG_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"{p.resolve()} not found - copy it from the project template")
    data = json.loads(p.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}       # "_comment" keys are notes


def load_campaign() -> dict:
    c = _read("campaign.json")
    env = {"ADSWAP_VIDEO": "creative", "ADSWAP_NEW_NUMBER": "new_number"}  # environment overrides (batch runs)
    for e, k in env.items():
        if os.environ.get(e):
            c[k] = os.environ[e]
    return c


def load_guidelines() -> dict:
    return _read("guidelines.json")
