"""Build site/index.html from the committed derived data in docs/data."""

import json
from pathlib import Path

import numpy as np

from hc.heston import NODES
from hc.site import build_html


def main() -> None:
    x, w = np.polynomial.legendre.leggauss(NODES)
    d = {"pricer": json.loads(Path("docs/data/pricer.json").read_text()),
         "synthetic": json.loads(Path("docs/data/synthetic.json").read_text()),
         "daily": json.loads(Path("docs/data/daily.json").read_text()),
         "forecast": json.loads(Path("docs/data/forecast.json").read_text()),
         "features": json.loads(Path("docs/data/features.json").read_text()),
         "check": json.loads(Path("runs/check.json").read_text()),
         "nodes": {"x": x.tolist(), "w": w.tolist()}}
    out = Path("site/index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(build_html(d), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
