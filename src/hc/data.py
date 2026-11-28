"""The local NIFTY options archive (HC_OPTIONS_DIR: the folder with nifty_options.parquet, built
by the implied-vol-surface work from NSE's F&O bhavcopy) and the NSE lake (HC_LAKE_DIR:
market.parquet), read with a date filter so nothing after LAST_DAY is ever loaded: the last year
before the latest data stays a sealed holdout."""

import os
from pathlib import Path

import pandas as pd

LAST_DAY = "2025-11-26"  # the sealed holdout starts the day after
PICK_END = "2019-12-31"  # every choice is made on data up to here; 2020 on is checked once
START = "2015-01-01"


def _dir(var: str) -> Path:
    d = os.environ.get(var)
    if not d:
        raise FileNotFoundError(f"set {var}")
    return Path(d)


def _end(end: str) -> pd.Timestamp:
    return min(pd.Timestamp(end), pd.Timestamp(LAST_DAY))


def options(end: str = LAST_DAY, start: str = START, columns: list[str] | None = None,
            options_dir=None) -> pd.DataFrame:
    """NIFTY option rows dated in [start, min(end, LAST_DAY)]."""
    d = Path(options_dir) if options_dir else _dir("HC_OPTIONS_DIR")
    return pd.read_parquet(d / "nifty_options.parquet", columns=columns,
                           filters=[("date", ">=", pd.Timestamp(start)), ("date", "<=", _end(end))])


def market(end: str = LAST_DAY, lake_dir=None) -> pd.DataFrame:
    """NIFTY and India VIX closes from the lake's market file, up to min(end, LAST_DAY)."""
    d = Path(lake_dir) if lake_dir else _dir("HC_LAKE_DIR")
    return pd.read_parquet(d / "market.parquet", columns=["date", "nifty", "vix"],
                           filters=[("date", "<=", _end(end))])


def svi_daily(end: str = LAST_DAY, options_dir=None) -> pd.DataFrame:
    """The implied-vol-surface work's daily SVI slices (derived/svi_daily.parquet beside the options
    folder), up to min(end, LAST_DAY)."""
    d = Path(options_dir) if options_dir else _dir("HC_OPTIONS_DIR")
    return pd.read_parquet(d.parent / "derived" / "svi_daily.parquet",
                           filters=[("date", "<=", _end(end))])
