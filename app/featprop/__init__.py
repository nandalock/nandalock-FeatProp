"""半自动标注 · 特征传播引擎。"""
from pathlib import Path

import yaml

PARAMS_PATH = Path(__file__).with_name("params.yaml")


def load_params(path: str | None = None) -> dict:
    with open(path or PARAMS_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
