import json

import numpy as np
import pandas as pd

import hc.reports as r


def fake_options():
    rows = []
    for d in pd.bdate_range("2017-01-02", periods=3):
        for e in (pd.Timestamp("2017-01-25"), pd.Timestamp("2017-02-23")):
            T = (e - d).days / 365
            for K in np.arange(7600, 9600, 100.0):
                for kind in ("CE", "PE"):
                    from hc import surface as s
                    p = s.black76(8500.0, K, T, 0.18, "call" if kind == "CE" else "put")
                    rows.append({"date": d, "expiry": e, "strike": K, "type": kind, "price": p,
                                 "settle": p, "contracts": 100, "oi": 1000, "fut_settle": 8500.0})
    return pd.DataFrame(rows)


def test_report_pricer_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "DATA", tmp_path)
    monkeypatch.setattr(r, "_options", lambda end: fake_options())
    monkeypatch.setattr(r, "MC_PATHS", 20_000)
    out = r.report_pricer(tmp_path)
    d = json.loads((tmp_path / "pricer.json").read_text())
    assert d["days"] == 3 and d["mc_max_vol_err"] < 0.05 and out
    assert (tmp_path / "pricer.png").exists()


def test_check_runs_once(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(r, "RUNS", tmp_path)
    (tmp_path / "check.json").write_text("{}")
    with pytest.raises(SystemExit):
        r.report_check(tmp_path)
