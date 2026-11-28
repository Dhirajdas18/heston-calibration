(() => {
  const D = JSON.parse(document.getElementById("hc-charts").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: 64 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid") }, x), yaxis: Object.assign({ gridcolor: css("--grid") }, y),
    legend: { orientation: "h", y: -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const bars = (groups, x, unit, fmt) => Object.entries(groups).map(([name, y], i) => ({ type: "bar", name, x, y,
    marker: { color: css(D.colors[i]) }, hovertemplate: "%{x}: %{y:" + fmt + "}" + unit + "<extra>" + name + "</extra>" }));
  function draw() {
    const colors = D.colors.map(css);
    Plotly.react("c-recovery", Object.entries(D.recovery.miss).map(([name, y], i) => ({ x: D.recovery.noise, y, mode: "lines+markers", name,
      line: { color: colors[i], width: 2 }, hovertemplate: "noise %{x} vol points: %{y:.1f}%<extra>" + name + "</extra>" })),
      base({ title: "Quote noise (vol points)" }, { title: "Typical miss (%)", rangemode: "tozero" }), cfg);
    Plotly.react("c-daily", bars(D.daily, ["Hidden strikes between", "Hidden end strikes (wings)"], " vol points", ".2f"),
      base({}, { title: "Average miss (vol points)", rangemode: "tozero" }, { barmode: "group" }), cfg);
    Plotly.react("c-forecast", bars(D.forecast.rel, D.forecast.h, "%", "+.1f"),
      base({ title: "Forecast horizon" }, { title: "Loss vs last 20 days (%)" }, { barmode: "group" }), cfg);
    Plotly.react("c-signals", bars({ "Heston added": D.signals }, ["Volatility, next 21 days", "Drawdown, next 21 days"], "%", "+.1f"),
      base({}, { title: "Error change (%, above 0 = worse)", zeroline: true }, { showlegend: false }), cfg);
    Plotly.react("c-checks", bars(D.checks.change, D.checks.periods, "%", "+.1f"),
      base({}, { title: "Error change (%, above 0 = worse)", zeroline: true }, { barmode: "group" }), cfg);
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
