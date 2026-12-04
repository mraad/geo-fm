"""Build docs/explainer.html (STE100 explainer) from the saved results.

python docs/build_explainer.py   (run with the project venv; reads results/, writes docs/explainer.html)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from geofm.bench import forest_scores  # noqa: E402

R = ROOT / "results"


def load(p):
  return json.loads((R / p).read_text())


def mse(v):
  v = np.asarray(v, float)
  return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


# ---- Phase 1: arcpy GWR (its own predictions) vs TabFM and the open-weight models, 5 seeds, same folds
def opt(p):
  return load(p) if (R / p).exists() else None


phase1 = []
for ds, label in (("synthetic", "Synthetic GWR grid (625 cells)"), ("georgia", "Georgia counties (159)")):
  runs = [load(f"phase1-{ds}/metrics.json")] + [load(f"phase1-{ds}-s{s}/metrics.json") for s in (1, 2, 3, 4)]
  p5 = {m: [opt(f"p5-{m}-{ds}-s{s}/metrics.json") for s in range(5)] for m in ("tabicl", "mitra")}
  for task, key, unit in (("continuous", "rmse", "RMSE"), ("binary", "log_loss", "log loss")):
    arc = [forest_scores(f"{ds}_{task}", s) for s in range(5)]
    cols = {"arcpy GWR (its own predictions)": [a["arcpy_gwr"][key] for a in arc],
            "GWR refit at each new point (gwr-cuda)": [r[task]["oos"]["gwr"][key] for r in runs],
            "TabFM, global, with x and y": [r[task]["oos"]["tabfm_global_xy"][key] for r in runs],
            "TabICLv2, global, with x and y (open)": [r[task]["oos"]["tabfm_global_xy"][key] for r in p5["tabicl"]],
            "Mitra, global, with x and y (open)": [r[task]["oos"]["tabfm_global_xy"][key] for r in p5["mitra"]],
            "Global linear model": [r[task]["oos"]["global_linear"][key] for r in runs],
            "arcpy Gradient Boosted": [a["arcpy_gradient_boosted"][key] for a in arc],
            "arcpy Forest-based": [a["arcpy_forest_based"][key] for a in arc]}
    rows = [[n, *mse(v), "TabICLv2" in n] for n, v in cols.items()]
    rows.insert(6, ["Local GW-TabFM (seed 0)", runs[0][task]["oos"]["gw_tabfm"][key], None, False])
    base = np.asarray(cols["arcpy GWR (its own predictions)"])
    diffs = {m: mse(np.asarray(cols[n]) - base) for m, n in (("TabFM", "TabFM, global, with x and y"),
                                                            ("TabICLv2", "TabICLv2, global, with x and y (open)"))}
    phase1.append({"title": f"{label}, {'regression' if task == 'continuous' else 'binary classification'}",
                   "unit": unit, "rows": rows, "diffs": diffs})

# ---- Coefficient maps (synthetic, continuous, beta 2): truth, GWR, GlobalGW, local GW-TabFM
g = np.load(R / "phase1-global-coef" / "synthetic_continuous_global_coefficients.npz")
loc = np.load(R / "phase1-synthetic" / "continuous_coefficients.npz")
maps = {"Truth": g["true"][:, 2], "GWR": g["gwr"][:, 2], "Global TabFM slopes": g["global_gw_tabfm"][:, 2],
        "Local GW-TabFM": loc["gw_tabfm"][:, 2]}
gc = load("phase1-global-coef/metrics.json")["synthetic_continuous"]["coef_rmse"]
coef_rmse = {"GWR": gc["gwr"]["C_X2"], "Global TabFM slopes": gc["global_gw_tabfm"]["C_X2"],
             "Local GW-TabFM": load("phase1-synthetic/metrics.json")["continuous"]["coef_rmse"]["gw_tabfm"]["C_X2"]}
maps_js = {k: [round(float(x), 2) for x in v] for k, v in maps.items()}

# ---- NorthSea wells
w = load("wells-northsea/metrics.json")
wname = {"nearest": "Nearest well", "idw": "Inverse distance (IDW)", "kriging_exponential": "Kriging, exponential",
         "kriging_matern32": "Kriging, Matern 3/2", "tabfm_xy": "TabFM, x and y", "tabfm_xy_country": "TabFM, x, y, country"}
wells = {e: [[wname[m], v["depth"]["rmse"], m.startswith("tabfm")] for m, v in w[e].items() if m != "sizes"] for e in ("time", "block")}
for tag, run in (("TabICLv2", "p5-wells-tabicl"), ("Mitra", "p5-wells-mitra")):  # open-weight models, same splits
  for e in ("time", "block"):
    wells[e] += [[wname[m].replace("TabFM", tag), v["depth"]["rmse"], False]
                 for m, v in load(f"{run}/metrics.json")[e].items() if m.startswith("tabfm")]
wsize = w["time"]["sizes"]

# ---- Phase 2 Chicago
p2 = load("phase2-chicago-8o-direct/metrics.json")
pname = {"persistence": "Persistence (no change)", "seasonal_naive": "Seasonal naive", "timesfm": "TimesFM",
         "timesfm_lag_cov": "TimesFM + neighbor series", "timesfm_blend": "TimesFM + neighbor blend",
         "gw_tabfm_direct": "GW-TabFM direct classifier"}
phase2 = [[pname[m], *mse([r["scores"][m]["accuracy"] for r in p2["runs"]]), m == "timesfm_lag_cov"] for m in p2["runs"][0]["scores"]]
p2diff = mse([r["scores"]["timesfm_lag_cov"]["accuracy"] - r["scores"]["persistence"]["accuracy"] for r in p2["runs"]])
n_origins, n_beats = len(p2["runs"]), p2["locations"]

# ---- Phase 5 step 2: real datasets (open TabICLv2 vs arcpy GWR) and Chicago 6 crime types x 12 origins
import base64  # noqa: E402

from geofm import data as gdata  # noqa: E402

REAL_KEY = {"continuous": "rmse", "binary": "log_loss", "count": "poisson_deviance"}
real_wins = 0
for d, t in gdata.REAL.items():
  tab = [load(f"p5-real-tabicl/{d}_s{s}.json")["oos"]["tabfm_global_xy"][REAL_KEY[t]] for s in range(5)]
  arc = [forest_scores(f"{d}_{t}", s)["arcpy_gwr"][REAL_KEY[t]] for s in range(5)]
  real_wins += mse(np.subtract(tab, arc))[0] < 0
n_real = len(gdata.REAL)
c12 = {b: [] for b in ("persistence", "seasonal_naive")}
for crime in gdata.CHICAGO_CRIMES:
  for r in load(f"p5-chicago12-{crime}-timesfm25/metrics.json")["runs"]:
    for b in c12:
      c12[b].append(r["scores"]["timesfm"]["accuracy"] - r["scores"][b]["accuracy"])
c12 = {b: mse(v) for b, v in c12.items()}
# ---- Phase 5 step 3: outside county data (places, election), plain vs + outside, 5 seeds
def _real(grp, d, m):
  t = gdata.REAL[d]
  v = [opt(f"p5-real-{grp}/{d}_s{s}.json") for s in range(5)]
  return [r["oos"][m][REAL_KEY[t]] for r in v] if all(r and m in r["oos"] for r in v) else None


def _arcrow(d, model, emb=None):
  t = gdata.REAL[d]
  v = [forest_scores(f"{d}-{emb}_{t}" if emb else f"{d}_{t}", s).get(model, {}).get(REAL_KEY[t]) for s in range(5)]
  return v if None not in v else None


def _cell(v):
  return "–" if v is None else f"{np.mean(v):.3f}"


out_rows = []
for name, plain, outs in (
    ("TabFM (non-commercial)", lambda d: _real("tabfm", d, "tabfm_global_xy"), lambda d: _real("tabfm-outside", d, "tabfm_outside_xy")),
    ("TabICLv2 (open)", lambda d: _real("tabicl", d, "tabfm_global_xy"), lambda d: _real("tabicl-outside", d, "tabfm_outside_xy")),
    ("arcpy Forest-based", lambda d: _arcrow(d, "arcpy_forest_based"), lambda d: _arcrow(d, "arcpy_forest_based", "outside")),
    ("Global linear model", lambda d: _real("baselines", d, "global_linear"), lambda d: _real("baselines-outside-gwr", d, "global_linear_outside")),
    ("arcpy GWR, 5 components", lambda d: _arcrow(d, "arcpy_gwr"), lambda d: _arcrow(d, "arcpy_gwr", "outpc5")),
    ("arcpy GWR, 24 columns", lambda d: _arcrow(d, "arcpy_gwr"), lambda d: _arcrow(d, "arcpy_gwr", "outside"))):
  cells = []
  for d in ("places", "election"):
    a0, a1 = plain(d), outs(d)
    pct = f" ({100 * (np.mean(a1) / np.mean(a0) - 1):+.0f} %)" if a0 and a1 else ""
    cells.append(f"{_cell(a0)} → {_cell(a1)}{pct}")
  out_rows.append(f"<tr><td>{name}</td><td class=n>{cells[0]}</td><td class=n>{cells[1]}</td></tr>")
OUT_ROWS = "\n".join(out_rows)

img = lambda n: "data:image/png;base64," + base64.b64encode((ROOT / "docs" / "img" / n).read_bytes()).decode()

DATA = json.dumps({"phase1": phase1, "maps": maps_js, "coef_rmse": coef_rmse, "wells": wells, "phase2": phase2})

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Geo FM Results</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Sofia+Sans+Condensed:wght@800&family=Instrument+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a research results report, STE100 sentences
   IDEA annual-report cover: one solid vermilion mass carries the finding
   PICTURE four coefficient maps of the same surface: truth, GWR, global TabFM, local TabFM
   COLOUR white / black / vermilion #e8401a; night vermilion on #120d0b; quiet grey for context
   TYPE Sofia Sans Condensed 800 + Instrument Sans
   LAYOUT finding and figures across the top, maps in a full-width row; one column of sections below */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#120d0b);--ink:light-dark(#111111,#f3ece8);--mut:light-dark(#5c5c5c,#b3aaa5);--acc:light-dark(#e8401a,#f2552c);--q:light-dark(#6b6b6b,#8c8c8c);--rule:light-dark(#e3e3e3,#33292499);--soft:light-dark(#fff1ec,#2a1712)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.55 "Instrument Sans",system-ui,sans-serif;overflow-x:clip}
h1,h2{font-family:"Sofia Sans Condensed","Arial Narrow",sans-serif;font-weight:800;letter-spacing:-.02em;line-height:1.05;text-wrap:balance;margin:0}
h1{font-size:clamp(34px,5vw,52px);max-width:22ch}
h2{font-size:clamp(26px,3.4vw,36px);margin-bottom:12px}
h3{font-size:17px;margin:22px 0 8px}
p,li{max-width:68ch}
.band{padding:clamp(28px,4vw,56px) max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
.top{background:var(--acc);color:#fff}
.top .lead{font-size:18px;max-width:60ch;margin:14px 0 0}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(10em,1fr));gap:12px 28px;margin-top:26px}
.figs b{display:block;font:800 clamp(30px,4vw,44px)/1 "Sofia Sans Condensed",sans-serif;white-space:nowrap}
.figs span{font-size:14px;opacity:.92}
.maps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:18px}
.map canvas{width:100%;aspect-ratio:1;display:block;border-radius:4px;image-rendering:pixelated;cursor:crosshair}
.map h3{margin:8px 0 2px;font-size:15px}
.map p{margin:0;font-size:14px;color:var(--mut)}
.scale{display:flex;align-items:center;gap:10px;font-size:13px;color:var(--mut);margin-top:12px}
.scale i{flex:0 1 220px;height:10px;border-radius:5px;background:linear-gradient(90deg,#fde6dd,#f59a7d,#e8401a,#8c2208)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:4px 8px;border-radius:4px;display:none;z-index:9}
nav.scroll{display:flex;gap:18px;overflow-x:auto;padding:12px max(5vw,16px);border-bottom:1px solid var(--rule);font-size:15px}
nav a{color:var(--ink);white-space:nowrap;flex:none}
@media(min-width:900px){nav.scroll{position:sticky;top:0;background:var(--bg);z-index:5}}
section{border-bottom:1px solid var(--rule)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:28px}
.chart h3{margin-top:0}
.row{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) 7.5em;gap:10px;align-items:center;padding:5px 0;font-size:14.5px}
.row .bar{height:14px;background:var(--q);border-radius:0 4px 4px 0;position:relative}
.row.hi .bar{background:var(--acc)}
.row.hi .nm{font-weight:600}
.row .err{position:absolute;top:-3px;height:20px;border-left:2px solid var(--ink);border-right:2px solid var(--ink);opacity:.55}
.row .v{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.note{font-size:14px;color:var(--mut);margin-top:6px}
.verdict{background:var(--soft);padding:10px 14px;border-radius:6px;margin-top:10px;font-size:15px}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{border-bottom:1px solid var(--rule);padding:7px 8px;text-align:left;vertical-align:top}
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto}
pre{overflow-x:auto;background:var(--soft);padding:12px 14px;border-radius:6px;font-size:14px}
code{overflow-wrap:anywhere}
ol li{margin-bottom:6px}
figure{margin:0}figcaption{font-size:14px;color:var(--mut);margin-top:8px}
svg.dia{width:100%;height:auto;max-width:980px;display:block;color:var(--ink)}
@media(max-width:820px){.maps{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:600px){.row{grid-template-columns:minmax(0,1fr) 6.5em}.row .bar{grid-column:1/-1;order:3}table{font-size:13px}th,td{padding:6px 4px}}
</style></head><body>
<header class="band top"><div class="wrap">
<h1>One global tabular model with coordinates matches or beats arcpy GWR. Open weights do it too.</h1>
<p class="lead">We tested tabular and time-series foundation models against the ArcGIS tools for spatial regression, classification and hot spot analysis. This page gives the results, the method and the limits.</p>
<div class="figs">
<div><b>__D0__</b><span>RMSE change of open TabICLv2 vs arcpy GWR, synthetic regression (± __D1__)</span></div>
<div><b>__RW__ / __RN__</b><span>real datasets where open TabICLv2 beats arcpy GWR</span></div>
<div><b>528 / 528</b><span>hot spot categories equal to arcpy 3.8.1</span></div>
<div><b>+__C12S__</b><span>hot spot forecast accuracy vs the same month last year, 6 crime types (± __C12SE__)</span></div>
</div></div></header>
<div class="band"><div class="wrap">
<h2>The global model draws the same coefficient surface as GWR</h2>
<p>Each map shows the coefficient of X2 at 625 places. The first map is the true value. Hover a cell to read its value.</p>
<div class="maps" id="maps"></div>
<div class="scale"><span id="lo"></span><i></i><span id="hi"></span></div>
</div></div>
<nav class="scroll"><a href="#built">What we built</a><a href="#phase1">Regression and classification</a><a href="#real">Real data</a><a href="#adapt">Outside data</a><a href="#wells">NorthSea wells</a><a href="#hotspot">Hot spot forecast</a><a href="#fidelity">Match with arcpy</a><a href="#failed">What did not work</a><a href="#run">How to run</a><a href="#limits">Limits</a></nav>

<section id="built" class="band"><div class="wrap">
<h2>What we built</h2>
<p>The project is in <code>~/GWorkspace/geo-fm</code>. It uses TabFM and TimesFM without change. It compares them with the ArcGIS tools on the same data and the same folds.</p>
<figure><svg class="dia" viewBox="0 0 980 250" role="img" aria-label="Data goes to three model routes; each route is compared with the matching ArcGIS tool on the same folds.">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>
<g font-size="13" fill="currentColor">
<rect x="10" y="85" width="170" height="80" rx="8" fill="none" stroke="currentColor"/>
<text x="95" y="115" text-anchor="middle" font-weight="600">Data</text><text x="95" y="135" text-anchor="middle">grid, Georgia,</text><text x="95" y="152" text-anchor="middle">NorthSea, Chicago</text>
<g stroke="currentColor" fill="none" marker-end="url(#ar)"><path d="M180 110 L290 45"/><path d="M180 125 L290 125"/><path d="M180 140 L290 205"/></g>
<rect x="292" y="15" width="250" height="60" rx="8" fill="var(--acc)"/><text x="417" y="40" text-anchor="middle" fill="#fff" font-weight="600">TabFM on x, y, X</text><text x="417" y="60" text-anchor="middle" fill="#fff">prediction + local slopes</text>
<rect x="292" y="95" width="250" height="60" rx="8" fill="none" stroke="currentColor"/><text x="417" y="120" text-anchor="middle" font-weight="600">TimesFM forecast</text><text x="417" y="140" text-anchor="middle">h months, with neighbor series</text>
<rect x="292" y="177" width="250" height="60" rx="8" fill="none" stroke="currentColor"/><text x="417" y="200" text-anchor="middle" font-weight="600">ehsa.py (NumPy)</text><text x="417" y="220" text-anchor="middle">Gi*, Mann-Kendall, 17 classes</text>
<g stroke="currentColor" fill="none" marker-end="url(#ar)"><path d="M542 45 L660 45"/><path d="M417 155 L417 173"/><path d="M542 205 L660 205"/></g>
<text x="602" y="38" text-anchor="middle">same folds</text><text x="425" y="168" text-anchor="start" font-size="12">append forecast, rerun</text><text x="602" y="198" text-anchor="middle">same cube</text>
<rect x="662" y="15" width="300" height="60" rx="8" fill="none" stroke="currentColor" stroke-dasharray="5 4"/><text x="812" y="40" text-anchor="middle" font-weight="600">arcpy GWR, Forest, Boosted</text><text x="812" y="60" text-anchor="middle">gwr-cuda + WinVM</text>
<rect x="662" y="175" width="300" height="60" rx="8" fill="none" stroke="currentColor" stroke-dasharray="5 4"/><text x="812" y="200" text-anchor="middle" font-weight="600">arcpy Emerging Hot Spot</text><text x="812" y="220" text-anchor="middle">ArcGIS Pro 3.8.1 on WinVM</text>
</g></svg><figcaption>Three routes. Each route is compared with the matching ArcGIS tool (dashed boxes) on the same data.</figcaption></figure>
<ul>
<li><b>GlobalGW.</b> One TabFM model reads x, y and the explanatory variables. A local coefficient is the slope of that model at one place. The output fields have the arcpy GWR names: <code>PREDICTED</code>, <code>INTRCPT</code>, <code>C_X1</code>.</li>
<li><b>Local GW-TabFM.</b> One TabFM fit for each place, on its nearest rows. We kept it as a negative result.</li>
<li><b>Hot spot forecast.</b> TimesFM forecasts each location. The forecast is added to the cube. Then the hot spot analysis runs again. Many sampled forecasts give a probability for each category.</li>
</ul>
</div></section>

<section id="phase1" class="band"><div class="wrap">
<h2>Regression and classification: the open TabICLv2 beats arcpy GWR in three cases and is equal in one</h2>
<p>All scores are out of sample, on spatial block folds. Lower is better. Each row is the mean of 5 seeds on the same folds; the whiskers are ± 1 standard error. Local GW-TabFM uses seed 0 only.</p>
<p>arcpy GWR does not refit GWR at a new point. It takes the coefficients of nearby training points. Its predictions are less accurate than a refit (gwr-cuda). We use arcpy as the reference, because that is the tool people use.</p>
<div class="cards" id="p1"></div>
</div></section>

<section id="real" class="band"><div class="wrap">
<h2>Real data: the open TabICLv2 beats arcpy GWR on __RW__ of __RN__ datasets</h2>
<p>We added __RN__ open datasets. Each dataset keeps its own task: a count, a yes/no answer or a value. arcpy GWR, Forest-based and Gradient Boosted used the same folds as the models. Each point is the mean of 5 seeds.</p>
<p><img src="__IMG_REAL__" alt="Change in prediction error against arcpy GWR on seven real datasets" style="width:100%;max-width:900px;background:#fff;border-radius:8px"></p>
<ul>
<li>Left of the line is better than arcpy GWR.</li>
<li><b>Tokyo deaths</b> is the one loss. The count follows the expected deaths. A count model (Poisson) is better there.</li>
<li><b>PM2.5</b>: the local GWR fits are not stable at sparse stations. A global linear model has half the GWR error.</li>
<li><b>2024 vote</b>: 85 % of counties voted Republican. Some neighborhoods have one class only. arcpy GWR ran only with 120 to 240 neighbors or more.</li>
<li>Forest-based is the best ArcGIS tool on this data. It is best on PM2.5 only.</li>
</ul>
<p class="note">Sources, licenses and changes to each dataset: <code>docs/datasets.md</code>. Large datasets use a sample of 10,000 rows.</p>
</div></section>

<section id="adapt" class="band"><div class="wrap">
<h2>Outside data helps every model that can use it. GWR cannot use it well.</h2>
<p>We added 24 columns about each county from public tables: the business mix (fast food, bars, gyms, grocery stores and more), the urban share and density, the USDA rural-urban code, natural amenities and food access. No column comes from the obesity data or the election data. We tested two county datasets: obesity (RMSE) and the 2024 vote (log loss). Lower is better. Each value is the mean of 5 seeds.</p>
<div class="scroll"><table><thead><tr><th>Method</th><th>Obesity: without → with</th><th>2024 vote: without → with</th></tr></thead><tbody>
__OUT_ROWS__
</tbody></table></div>
<ul>
<li>On the vote, the error is about 20 % lower for the foundation models, Forest-based and the linear model. On obesity, the gain is 3 to 5 %.</li>
<li>GWR fits a full model in each neighborhood, so 24 more columns are too many. With 5 principal components, arcpy GWR is better on obesity and worse on the vote.</li>
<li>With all 24 columns on the vote, ArcGIS Pro 3.8.1 stops the Python process during the GWR search. ArcGIS Pro 3.7.3 fits the same data, so that row comes from 3.7.3. We wrote a report for Esri: <code>reports/esri-gwr-crash/</code>.</li>
</ul>
<h3>Two other changes</h3>
<ul>
<li><b>Counts as rates.</b> On Tokyo deaths, the model predicts deaths ÷ expected deaths. Then we multiply by the expected deaths. The extra error of TabICLv2 against arcpy GWR goes from +0.55 to +0.17 (Poisson deviance). arcpy GWR is still better.</li>
<li><b>Location embeddings.</b> SatCLIP (from satellite images) and pdfm_lite (a small graph model of each dataset) did not help. The mean of the covariates of the 8 nearest places helped a little: −1.5 % to −8 %.</li>
</ul>
<p class="note">gwr-cuda now stops with arcpy error 110242 when a neighborhood has one class only, as arcpy does. Its bandwidth search then starts at the same floor as arcpy. Its vote error went from 0.409 to 0.380.</p>
</div></section>

<section id="wells" class="band"><div class="wrap">
<h2>NorthSea wells: TabFM predicts water depth better than kriging</h2>
<p>The data has __WN__ wells. We kept only the first well at each surface location, because later sidetracks share that location. All methods predict log depth. Lower is better.</p>
<div class="cards" id="wl"></div>
<p class="note">Kriging uses the fit and krige functions from spatial-stats-lab (WLS variogram, 32 neighbors). The Matern 3/2 kriging failed in one block fold, so its block score is not shown. Each split is one run: there is no standard error. TabICLv2 is about equal to TabFM. Mitra is worse than kriging here.</p>
</div></section>

<section id="hotspot" class="band"><div class="wrap">
<h2>Hot spot forecast: better than no change, and a little better than last year's same month</h2>
<p>Six Chicago crime types, about 275 police beats, months 2016 to 2024. At each of 12 origins we hide 6 months. TimesFM 2.5 forecasts each beat. Then the hot spot analysis runs again. We compare the predicted category with the true category.</p>
<p><img src="__IMG_HOT__" alt="TimesFM 2.5 accuracy minus each baseline, per crime type" style="width:100%;max-width:900px;background:#fff;border-radius:8px"></p>
<div><h3>How to read it</h3><ul>
<li>"Persistence" keeps the last known category. "Seasonal naive" uses the same month of last year.</li>
<li>Against persistence, the forecast is better for all 6 crime types: +__C12P__ ± __C12PE__ on average.</li>
<li>Against seasonal naive, the gain is smaller: +__C12S__ ± __C12SE__. Assault and battery follow the calendar. For them, last year's same month is as good as the forecast.</li>
<li>TimesFM 3.0 gives the same result. Chronos-2 is a little lower. The mean series of the nearby beats, as a covariate, adds about 0.017.</li>
<li>The standard error treats the 72 crime and origin pairs as independent. The true error is a little larger.</li></ul></div>
</div></section>

<section id="fidelity" class="band"><div class="wrap">
<h2>The NumPy hot spot analysis is equal to arcpy</h2>
<p>We ran arcpy Emerging Hot Spot Analysis on the Parallels VM WinVM (ArcGIS Pro 3.8.1). We compared every value with <code>ehsa.py</code> on two cubes: 528 locations, 20 time steps.</p>
<div class="scroll"><table><thead><tr><th>Value</th><th>Result</th></tr></thead><tbody>
<tr><td>Gi* z-score of each bin</td><td>equal, largest difference 0.0</td></tr>
<tr><td>Bin class (−3 to 3)</td><td>equal in all bins</td></tr>
<tr><td>Mann-Kendall trend z</td><td>equal, largest difference 0.0</td></tr>
<tr><td>Category of each location</td><td>528 of 528 equal</td></tr></tbody></table></div>
<h3>Three rules that the Esri help does not give</h3>
<ol><li>A bin is hot or cold at 90 % confidence. FDR runs separately at 90, 95 and 99 %.</li>
<li>The 90 % rule is strict. A location that is hot in exactly 18 of 20 steps is not Persistent.</li>
<li>The trend is significant when p is less than 0.10.</li></ol>
</div></section>

<section id="failed" class="band"><div class="wrap">
<h2>What did not work</h2>
<ul>
<li><b>Local contexts.</b> A TabFM fit on the nearest rows of each place is worse than GWR and worse than the global model. It is also slow: one model call for each place.</li>
<li><b>Slopes for classification.</b> The slopes of the TabFM classifier do not find the true logit coefficients (correlation near 0).</li>
<li><b>Direct hot spot classifier.</b> It is worse than persistence.</li>
<li><b>Location embeddings.</b> SatCLIP and pdfm_lite gave no gain. pdfm_lite made three datasets worse.</li>
</ul></div></section>

<section id="run" class="band"><div class="wrap">
<h2>How to run</h2>
<ol>
<li>Go to the project folder: <code>cd ~/GWorkspace/geo-fm</code>.</li>
<li>Run the tests. They do not download weights.<pre>.venv/bin/python -m unittest discover -s tests -v</pre></li>
<li>Run the regression benchmark. Add <code>--no-local</code> to skip the slow local method.<pre>.venv/bin/python -m geofm.bench --out results/my-run --no-local</pre></li>
<li>Run the hot spot forecast. Use <code>--crime</code> for other crime types.<pre>.venv/bin/python -m geofm.bench_ehsa --crime robbery --origins 12 --forecaster timesfm25 --out results/my-hotspot</pre></li>
<li>Run one model on the real datasets.<pre>.venv/bin/python -m geofm.bench_real --group tabicl --out results/my-real</pre></li>
<li>Make all result tables.<pre>.venv/bin/python -m geofm.compare</pre></li>
<li>Run the NorthSea test.<pre>.venv/bin/python -m geofm.bench_wells --out results/my-wells</pre></li>
<li>For a faster run, use a DGX Spark (NVIDIA GB10, about 2 times the Mac GPU). Use the same commands with <code>--device cuda</code>.</li>
</ol></div></section>

<section id="limits" class="band"><div class="wrap">
<h2>Limits</h2>
<ul>
<li>The TabFM and TimesFM 3.0 weights have a non-commercial license. Use their results for research only. TabICLv2, Mitra, TimesFM 2.5 and Chronos-2 have open licenses.</li>
<li>The synthetic grid is not real data. The real datasets use a sample of 10,000 rows or less.</li>
<li>The hot spot test uses one city.</li>
<li>TabFM on the Mac GPU needs float32 targets. This is a bug in TabFM (<code>classifier_and_regressor.py:2083</code>). geo-fm sets float32; TabFM is not changed.</li>
<li>The space-time model (phase 3) and model training (phase 4) are not built.</li>
</ul></div></section>
<div id="tip"></div>
<script>
{
const D=__DATA__;
const fmt=(v,d=3)=>v.toFixed(d);
const tip=document.getElementById('tip');
const ramp=t=>{const s=[[253,230,221],[245,154,125],[232,64,26],[140,34,8]];t=Math.max(0,Math.min(1,t))*3;const i=Math.min(2,Math.floor(t)),f=t-i,a=s[i],b=s[i+1];return `rgb(${a.map((x,k)=>Math.round(x+(b[k]-x)*f)).join(',')})`};
const all=Object.values(D.maps).flat();const lo=Math.min(...D.maps.Truth),hi=Math.max(...D.maps.Truth);
document.getElementById('lo').textContent=fmt(lo,1);document.getElementById('hi').textContent=fmt(hi,1)+' (values past the ends are clipped)';
const mapsEl=document.getElementById('maps');
mapsEl.innerHTML=Object.keys(D.maps).map((k,i)=>`<div class="map"><canvas width="25" height="25" id="m${i}" aria-label="${k} coefficient map"></canvas><h3>${k}</h3><p>${k==='Truth'?'the value used to make the data':'error vs truth: RMSE '+fmt(D.coef_rmse[k],2)}</p></div>`).join('');
Object.entries(D.maps).forEach(([k,v],i)=>{const c=document.getElementById('m'+i),x=c.getContext('2d');
v.forEach((z,j)=>{x.fillStyle=ramp((z-lo)/(hi-lo));x.fillRect(j%25,24-Math.floor(j/25),1,1)});
c.addEventListener('mousemove',e=>{const r=c.getBoundingClientRect(),u=Math.floor((e.clientX-r.left)/r.width*25),w=24-Math.floor((e.clientY-r.top)/r.height*25);
const z=v[w*25+u];if(z===undefined)return;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';tip.textContent=`${k}: ${fmt(z,2)} at u=${u}, v=${w}`});
c.addEventListener('mouseleave',()=>tip.style.display='none')});
const bars=(rows,lower,dec)=>{const mx=Math.max(...rows.map(r=>r[1]+(r[2]||0)));return rows.map(r=>{const w=r[1]/mx*100,e=r[2]?r[2]/mx*100:0;
return `<div class="row${r[3]?' hi':''}"><span class="nm">${r[0]}</span><div class="bar" style="width:${w}%">${e?`<i class="err" style="left:calc(100% - ${e}%);width:${2*e}%"></i>`:''}</div><span class="v">${fmt(r[1],dec)}${r[2]?' ± '+fmt(r[2],dec):''}</span></div>`}).join('')};
document.getElementById('p1').innerHTML=D.phase1.map(c=>{const v=Object.entries(c.diffs).map(([m,d])=>`${m} − arcpy GWR: ${d[0]>0?'+':''}${fmt(d[0])} ± ${fmt(d[1])}. ${Math.abs(d[0])>2*d[1]?(d[0]<0?m+' is better':'arcpy GWR is better'):'No clear difference'}.`).join('<br>');
return `<div class="chart"><h3>${c.title} (${c.unit})</h3>${bars(c.rows,true,3)}<div class="verdict">${v}</div></div>`}).join('');
const wl=document.getElementById('wl');
wl.innerHTML=[['time','Wells from 2010, predicted from older wells'],['block','Spatial block folds (5)']].map(([e,t])=>`<div class="chart"><h3>${t} (RMSE, m)</h3>${bars(D.wells[e].filter(r=>r[1]<1e4),true,1)}</div>`).join('');
}
</script></body></html>
"""

html = (HTML.replace("__DATA__", DATA)
        .replace("__D0__", f"{phase1[0]['diffs']['TabICLv2'][0]:.3f}").replace("__D1__", f"{phase1[0]['diffs']['TabICLv2'][1]:.3f}")
        .replace("__RW__", str(real_wins)).replace("__RN__", str(n_real))
        .replace("__C12S__", f"{c12['seasonal_naive'][0]:.3f}").replace("__C12SE__", f"{c12['seasonal_naive'][1]:.3f}")
        .replace("__C12P__", f"{c12['persistence'][0]:.3f}").replace("__C12PE__", f"{c12['persistence'][1]:.3f}")
        .replace("__OUT_ROWS__", OUT_ROWS).replace("__IMG_REAL__", img("real-data.png")).replace("__IMG_HOT__", img("hotspot.png"))
        .replace("__WN__", f"{wsize['train'] + wsize['test']:,}").replace("__NB__", str(n_beats)).replace("__NO__", str(n_origins)))
out = ROOT / "docs" / "explainer.html"
out.write_text(html)
print(out, f"{len(html) / 1024:.0f} KB")
