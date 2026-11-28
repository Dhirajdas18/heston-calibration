"""The Heston lab: one static page built from the committed derived data (docs/data)."""

import datetime
import json
import re
from pathlib import Path
from string import Template

from hc import plots

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
ICON = (
    "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E"
    "%3Cpath d=%22M1 8h3l1-4 2 8 2-6 1 2h5%22 fill=%22none%22"
    " stroke=%22%232a78d6%22 stroke-width=%221.8%22 stroke-linejoin=%22round%22/%3E"
    "%3C/svg%3E"
)
HERE = Path(__file__).parent
CHARTS = (HERE / "charts.js").read_text(encoding="utf-8")
LAB = (HERE / "lab.html").read_text(encoding="utf-8")
PAGE = Template((HERE / "page.html").read_text(encoding="utf-8"))
REPO = "https://github.com/Dhirajdas18/heston-calibration"


def lab_section(d: dict) -> str:
    p = d["pricer"]
    fill = {"$nodes": json.dumps(d["nodes"], separators=(",", ":")),
            "$mcgap": f"{100 * p['mc_max_vol_err']:.2f}", "$days": f"{p['days']:,}"}
    lab = LAB
    for k, v in fill.items():
        lab = lab.replace(k, v)
    return (lab + recovery_table(d["synthetic"]) + daily_table(d["daily"])
            + forecast_html(d["forecast"]) + features_html(d["features"])
            + check_html(d["check"], d["features"]) + VERDICT + charts_js(d))


def charts_js(d: dict) -> str:
    """The results charts (charts.js), drawn in the browser from the saved numbers."""
    syn, dly, fc, ft, ck = d["synthetic"], d["daily"], d["forecast"], d["features"], d["check"]
    noise = (0.0, 0.0025, 0.005, 0.01)
    pars = {"v0": "v0", "kappa": "κ", "theta": "θ", "xi": "ξ", "var21": "21-day variance"}
    fits = {"free": "Heston free", "stab": "Heston stabilised", "svi": "SVI"}
    fnames = {"heston_free_scaled": "Heston free", "heston_stab_scaled": "Heston stabilised",
              "atm_scaled": "At-the-money implied", "garch_scaled": "GJR-GARCH", "ewma": "EWMA"}
    hs = sorted(fc["h"], key=int)
    periods = {"2015–2019 (choice period)": ft["targets"]}
    periods |= {f"{w.replace('-', '–')} (checked once)": r for w, r in ck["windows"].items()}
    data = {
        "colors": ["--accent", "--accent-2", "--green", "--violet", "--muted"],
        "recovery": {"noise": [100 * n for n in noise],
                     "miss": {n: [100 * syn["table"][f"normal|{x}"][k] for x in noise]
                              for k, n in pars.items()}},
        "daily": {n: [100 * dly["between"][k], 100 * dly["wings"][k]] for k, n in fits.items()},
        "forecast": {"h": [f"Next {h} days" for h in hs],
                     "rel": {n: [100 * fc["h"][h]["rel"][c][0] for h in hs]
                             for c, n in fnames.items()}},
        "signals": [100 * ft["targets"][y]["change"] for y in ("y_vol", "y_dd")],
        "checks": {"periods": list(periods),
                   "change": {n: [100 * r[y]["change"] for r in periods.values()]
                              for y, n in (("y_vol", "Volatility error"),
                                           ("y_dd", "Drawdown error"))}},
    }
    return ('<script id="hc-charts" type="application/json">' + json.dumps(data) + "</script>\n"
            "<script>\n" + CHARTS + "</script>")


VERDICT = """
<h3 id="verdict">What to use</h3>
<ul class="plain">
<li>To describe the smile: SVI fitted to each expiry. It missed held-out quotes least in every
period.</li>
<li>To forecast NIFTY’s volatility: at-the-money implied vol or India VIX, scaled by its past
average miss. Heston’s expected variance does about as well, at the cost of a daily
calibration.</li>
<li>As warning signs for the next month: India VIX, implied vol, skew and the risk premium. Adding
Heston’s numbers never helped and made 2023–2025 clearly worse.</li>
<li>Heston itself: a clean way to see what each number does to the smile (the lab above), not a
signal.</li>
</ul>"""


def check_html(c: dict, f: dict) -> str:
    """The once-only checks with 2015-2019 coefficients frozen."""
    rows = [f"<tr><th scope=\"row\">2015–2019 (choice period)</th>"
            f"<td>{100 * f['targets']['y_vol']['change']:+.1f}%</td>"
            f"<td>{100 * f['targets']['y_dd']['change']:+.1f}%</td></tr>"]
    for w, r in c["windows"].items():
        rows.append(f"<tr><th scope=\"row\">{w.replace('-', '–')} (checked once)</th>"
                    f"<td>{100 * r['y_vol']['change']:+.1f}% (p {r['y_vol']['p']:.3f})</td>"
                    f"<td>{100 * r['y_dd']['change']:+.1f}% (p {r['y_dd']['p']:.3f})</td></tr>")
    return f"""
<h3 id="checks">Later years, checked once</h3>
<p class="note">How to read it: the same comparison with everything frozen at its 2015–2019 values,
run once on later years after the rule was written down and published. Above zero means adding
Heston’s numbers made the forecast worse.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Once-only checks">
<table class="data"><thead><tr><th scope="col">Period</th>
<th scope="col">Volatility error change</th><th scope="col">Drawdown error change</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<div id="c-checks" class="sim-chart short" role="img"
aria-label="Bar chart: change in volatility and drawdown forecast error when Heston’s numbers
are added, 2015–2019 against the later periods checked once"></div>"""


def features_html(r: dict) -> str:
    """Control model against control + Heston, out of sample, for both targets."""
    rows = []
    for y, name in (("y_vol", "Volatility, next 21 days"), ("y_dd", "Drawdown, next 21 days")):
        t = r["targets"][y]
        rows.append(f"<tr><th scope=\"row\">{name}</th><td>{100 * t['change']:+.1f}%</td>"
                    f"<td>{t['t']:.2f}</td><td>{t['p']:.3f}</td></tr>")
    verdict = "passes" if r["pass"] else "fails"
    return f"""
<h3 id="signals">Do Heston’s numbers add warning signs?</h3>
<p class="note">How to read it: a model that already knows India VIX, 30-day at-the-money
implied vol, the skew (95% put minus 105% call) and the gap between implied and recent realised
vol, refitted monthly on past data only, against the same model plus Heston’s vol of vol, spot–vol
correlation, v0 − θ and expected variance. The first column is the change in forecast error
when Heston is added (below zero would mean it helps). The rule set in advance (better, with p
below 0.05, on either target) {verdict} on {r['first'][:4]}–{r['last'][:4]}.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Heston feature test">
<table class="data"><thead><tr><th scope="col">Target</th><th scope="col">Error change</th>
<th scope="col">t</th><th scope="col">p</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<div id="c-signals" class="sim-chart short" role="img"
aria-label="Bar chart: change in forecast error for volatility and drawdown when Heston’s numbers
are added, 2015–2019"></div>"""


def forecast_html(r: dict) -> str:
    """QLIKE of each scaled forecast against the 20-day variance, by horizon."""
    names = {"heston_free_scaled": "Heston free", "heston_stab_scaled": "Heston stabilised",
             "atm_scaled": "At-the-money implied", "garch_scaled": "GJR-GARCH", "ewma": "EWMA"}
    hs = sorted(r["h"], key=int)
    head = "".join(f"<th scope=\"col\">Next {h} days</th>" for h in hs)
    rows = "".join(
        f"<tr><th scope=\"row\">{n}</th>"
        + "".join(f"<td>{100 * r['h'][h]['rel'][c][0]:+.1f}%</td>" for h in hs) + "</tr>"
        for c, n in names.items())
    return f"""
<h3 id="forecast">Forecasting NIFTY’s volatility</h3>
<p class="note">How to read it: each forecast of how much NIFTY will move over the next 5, 21 or
63 trading days, scored against what happened (QLIKE loss), shown relative to simply using the last
20 days’ variance: −30% means 30% less loss. Forecasts run high on average (at 21 days,
at-the-money implied is {r['h']['21']['ratio']['atm']:.2f} times what happened, Heston
{r['h']['21']['ratio']['heston_free']:.2f}), so each is scaled by its average miss over windows that
had already ended. Rule fixed in advance: free and stabilised Heston were compared at 21 days;
{r['winner_reason']}, so the {r['winner']} fit goes forward.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Forecast scores">
<table class="data"><thead><tr><th scope="col">Forecast</th>{head}</tr></thead>
<tbody>{rows}</tbody></table></div>
<div id="c-forecast" class="sim-chart" role="img"
aria-label="Bar chart: loss of each scaled forecast relative to the last 20 days’ variance, at 5, 21
and 63 days"></div>"""


def daily_table(r: dict) -> str:
    """Hold-out misses and day-to-day changes of the daily NIFTY fits."""
    rows = []
    for key, name in (("free", "Heston free"), ("stab", "Heston stabilised"), ("svi", "SVI")):
        st = r["stability"].get(key)
        steady = (f"<td>{100 * st['kappa']:.1f}%</td><td>{100 * st['var21']:.1f}%</td>" if st
                  else "<td>–</td><td>–</td>")
        rows.append(f"<tr><th scope=\"row\">{name}</th><td>{100 * r['between'][key]:.2f}</td>"
                    f"<td>{100 * r['wings'][key]:.2f}</td>{steady}</tr>")
    return f"""
<h3 id="daily">Daily NIFTY fits, {r['first'][:4]}–{r['last'][:4]}</h3>
<p class="note">How to read it: every trading day the model is refitted without some quotes,
then judged on them: “between” hides every third strike inside the range, “wings” the two lowest
and two highest strikes. Misses are averages in vol points ({r['days']:,} days). The last two
columns show how much the numbers move from one day to the next (median): the pull-back speed κ
and the variance expected over the next 21 days.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Daily fit results">
<table class="data">
<thead><tr><th scope="col">Fit</th><th scope="col">Miss, between</th>
<th scope="col">Miss, wings</th><th scope="col">Daily change in κ</th>
<th scope="col">Daily change in 21-day variance</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<div id="c-daily" class="sim-chart short" role="img"
aria-label="Bar chart: average hold-out miss in vol points for Heston free, Heston stabilised and
SVI, between strikes and at the wings"></div>"""


def recovery_table(syn: dict) -> str:
    """Median error of each fitted number on made-up days, by how noisy the quotes are."""
    rows = []
    for noise in (0.0, 0.0025, 0.005, 0.01):
        t = syn["table"][f"normal|{noise}"]
        cells = "".join(f"<td>{100 * t[n]:.1f}%</td>" for n in ("v0", "kappa", "theta", "xi"))
        rows.append(f"<tr><th scope=\"row\">{100 * noise:g}</th>{cells}<td>{t['rho']:.3f}</td>"
                    f"<td>{100 * t['var21']:.1f}%</td></tr>")
    return f"""
<h3 id="recovery">Which numbers can be pinned down</h3>
<p class="note">How to read it: made-up days with known Heston numbers (v0 2.5%, κ 2, θ 4%,
ξ 0.6, ρ −0.7; 4 expiries × 30 strikes), noise added to the quotes, refitted 20 times. Each cell
is the typical (median) miss. Reversion speed κ is the hardest; the variance expected over the
next 21 days, which mixes v0, κ and θ, is the easiest.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Recovery errors">
<table class="data">
<thead><tr><th scope="col">Quote noise (vol points)</th><th scope="col">v0</th>
<th scope="col">κ</th><th scope="col">θ</th><th scope="col">ξ</th><th scope="col">ρ (abs)</th>
<th scope="col">21-day variance</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<div id="c-recovery" class="sim-chart" role="img"
aria-label="Line chart: typical miss of v0, κ, θ, ξ and 21-day variance as quote noise rises from 0
to 1 vol point"></div>"""


def method_section(_: dict) -> str:
    return """<ul class="plain">
<li>Heston: the forward moves with volatility √v; v drifts back to θ at speed κ, with its own
randomness ξ, correlated ρ with the forward’s moves; v0 is today’s variance.</li>
<li>Prices from the model’s characteristic function (the “little trap” form) through Lewis’s
single integral, 512-point Gauss–Legendre; implied volatility by Black-76 with a 6.5% rate.</li>
<li>Quotes: each day’s out-of-the-money NIFTY options, cleaned and with forwards from put–call
parity, by the same rules as the implied-volatility-surface work.</li>
</ul>"""


SECTIONS = [
    ("Heston lab", "Move the model’s five numbers and watch the smile. Research only, not "
     "investment advice.", lab_section),
    ("Method and caveats", "How the numbers are built.", method_section),
]


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_html(d: dict) -> str:
    parts, nav = [], []
    for title, blurb, make in SECTIONS:
        sid = _slug(title)
        nav.append(f'<li><a href="#{sid}">{title}</a></li>')
        parts.append(f'<section id="{sid}">\n<h2>{title}</h2>\n<p>{blurb}</p>\n{make(d)}\n'
                     "</section>")
    dk, s = plots.DARK, plots.SERIES
    return PAGE.substitute(
        updated=datetime.date.today().strftime("%d %b %Y").lstrip("0"),
        icon=ICON, font=FONT, repo=REPO,
        surface=plots.SURFACE, text=plots.TEXT, text2=plots.TEXT_2, grid=plots.GRID,
        accent=s[0], accent2=s[1], green=s[2], violet=s[6], muted=plots.MUTED,
        d_surface=dk[plots.SURFACE], d_text=dk[plots.TEXT], d_text2=dk[plots.TEXT_2],
        d_grid=dk[plots.GRID], d_accent=dk[s[0]], d_accent2=dk[s[1]], d_green=dk[s[2]],
        d_violet=dk[s[6]], d_muted="#6b6a64",
        nav="\n".join(nav), sections="\n".join(parts),
    )
