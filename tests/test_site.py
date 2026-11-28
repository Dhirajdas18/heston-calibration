import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hc.heston import NODES, implied
from hc.site import build_html


def _html():
    x, w = np.polynomial.legendre.leggauss(NODES)
    d = {"pricer": json.loads(Path("docs/data/pricer.json").read_text()),
         "synthetic": json.loads(Path("docs/data/synthetic.json").read_text()),
         "daily": json.loads(Path("docs/data/daily.json").read_text()),
         "forecast": json.loads(Path("docs/data/forecast.json").read_text()),
         "features": json.loads(Path("docs/data/features.json").read_text()),
         "check": json.loads(Path("runs/check.json").read_text()),
         "nodes": {"x": x.tolist(), "w": w.tolist()}}
    return build_html(d)


def test_site_builds():
    html = _html()
    assert "Heston lab" in html and "The smile Heston draws" in html
    assert "Which numbers can be pinned down" in html and "Daily NIFTY fits" in html
    assert "Forecasting NIFTY’s volatility" in html and "add warning signs" in html
    assert "Later years, checked once" in html and "What to use" in html
    for c in ("c-recovery", "c-daily", "c-forecast", "c-signals", "c-checks"):
        assert f'id="{c}"' in html and f'Plotly.react("{c}"' in html
    assert not re.search(r"\$[a-z_]+\b", html.split("<script")[0])
    assert "$nodes" not in html and ("quant" + "-lab") not in html.lower()


def test_lab_formulas_match_python_in_node(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node not installed")
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(20):
        p = {"v0": float(rng.uniform(0.01, 0.09)), "theta": float(rng.uniform(0.01, 0.09)),
             "kappa": float(rng.uniform(0.5, 5)), "xi": float(rng.uniform(0.1, 1.0)),
             "rho": float(rng.uniform(-0.9, 0.3))}
        T = float(rng.uniform(10, 400)) / 365
        k = float(rng.uniform(-0.2, 0.15))
        K = 100 * np.exp(k)
        cases.append({"p": p, "T": T, "K": K,
                      "iv": float(implied(100.0, [K], T, p, "put" if K < 100 else "call")[0])})
    js = re.search(r'<script id="hc-math">(.*?)</script>', _html(), re.S).group(1)
    f = tmp_path / "check.js"
    f.write_text("globalThis.window = globalThis;\n" + js + f"\nconst C = {json.dumps(cases)};\n"
                 "console.log(JSON.stringify(C.map((c) => hcImplied(100, c.K, c.T, c.p))));")
    got = json.loads(subprocess.run(["node", str(f)], capture_output=True, text=True,
                                    check=True).stdout)
    for c, g in zip(cases, got, strict=True):
        assert abs(g - c["iv"]) < 1e-6
