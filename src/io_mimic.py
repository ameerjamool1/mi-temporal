"""Reading MIMIC tables (in chunks, filtered) and saving local intermediate tables."""
from pathlib import Path

import pandas as pd


def mimic_file(cfg, module, table):
    """Path of a MIMIC-IV table, e.g. mimic_file(cfg, 'hosp', 'labevents')."""
    p = cfg["paths"]["mimic"] / module / f"{table}.csv.gz"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def read_filtered(path, usecols, filter_col=None, keep=None, dtype=None,
                  parse_dates=(), chunksize=5_000_000, label=""):
    """Read a big csv.gz in chunks, keeping only rows where filter_col is in keep.
    Returns (dataframe, total rows read)."""
    keep = set(keep) if keep is not None else None
    parts, total, kept = [], 0, 0
    for i, chunk in enumerate(pd.read_csv(path, usecols=usecols, dtype=dtype,
                                          chunksize=chunksize, low_memory=False)):
        total += len(chunk)
        if keep is not None:
            chunk = chunk[chunk[filter_col].isin(keep)]
        kept += len(chunk)
        parts.append(chunk)
        print(f"  {label} chunk {i + 1}: {total:,} rows read, {kept:,} kept", flush=True)
    df = pd.concat(parts, ignore_index=True)
    for c in parse_dates:
        df[c] = pd.to_datetime(df[c])
    return df, total


# ---- local intermediate tables (data_local/) --------------------------------
def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_local(df, path_no_ext: Path):
    """Save as parquet if pyarrow is installed, otherwise as pickle. Returns the path."""
    if _has_parquet():
        p = path_no_ext.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = path_no_ext.with_suffix(".pkl")
        df.to_pickle(p)
    return p


def load_local(path_no_ext: Path):
    """Load a table saved with save_local, or None if it does not exist."""
    for suffix, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        p = path_no_ext.with_suffix(suffix)
        if p.exists():
            return reader(p)
    return None
