"""Load config.yaml and resolve all paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        p = Path(value).expanduser()
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
    for key in ("data_local", "reports", "figures"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    if not (cfg["paths"]["mimic"] / "hosp").exists():
        raise FileNotFoundError(f"MIMIC-IV not found at {cfg['paths']['mimic']} (check config.yaml)")
    return cfg
