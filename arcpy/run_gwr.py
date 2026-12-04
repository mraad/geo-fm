"""arcpy.stats.GWR on spatial CV folds, predicting the held-out fold. Runs on WinVM.

python run_gwr.py CASE.csv OUTDIR

CASE.csv: the same file as run_forest.py (row, x, y, X1..Xp, target, fold, task = continuous | binary | count).
For each fold: GWR (CONTINUOUS, BINARY or COUNT, adaptive bisquare, NUMBER_OF_NEIGHBORS chosen by
GOLDEN_SEARCH on AICc) on the other folds, with prediction at this fold's locations.
Explanatory variables are X1..Xp only (x, y are the locations), as in geofm's GWR baseline.
Writes OUTDIR/predictions.csv (row, fold, model=GWR, predicted, prob_1) and OUTDIR/meta.json.
"""

import csv
import json
import os
import re
import sys

import arcpy

src, outdir = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(outdir, exist_ok=True)
arcpy.env.overwriteOutput = True
gdb = os.path.join(outdir, "work.gdb")
if not arcpy.Exists(gdb):
  arcpy.management.CreateFileGDB(outdir, "work.gdb")

rows = list(csv.DictReader(open(src)))
feats = [c for c in rows[0] if c.startswith("X") and c[1:].isdigit()]
task = rows[0]["task"]
binary, count = task == "binary", task == "count"
sr = arcpy.SpatialReference(32633)
UNIT, X0, Y0 = 1000.0, 500000.0, 5000000.0  # same grid-to-UTM mapping as run_forest.py / run_ehsa.py


def make_fc(name, subset):
  fc = os.path.join(gdb, name)
  arcpy.management.CreateFeatureclass(gdb, name, "POINT", spatial_reference=sr)
  arcpy.management.AddField(fc, "ROWID", "LONG")
  for f in feats:
    arcpy.management.AddField(fc, f, "DOUBLE")
  arcpy.management.AddField(fc, "TARGET", "SHORT" if binary else "LONG" if count else "DOUBLE")
  with arcpy.da.InsertCursor(fc, ["SHAPE@XY", "ROWID"] + feats + ["TARGET"]) as cur:
    for r in subset:
      xy = (X0 + UNIT * float(r["x"]), Y0 + UNIT * float(r["y"]))
      t = int(float(r["target"])) if binary or count else float(r["target"])
      cur.insertRow([xy, int(r["row"])] + [float(r[f]) for f in feats] + [t])
  return fc


def gwr(tr, te, fit_fc, pred_fc):
  """GWR with prediction at te. ERROR 110222 (local multicollinearity) or 110242 (a neighborhood with one
  class or too little variation): double the golden-search lower bound (default 30) and retry.
  geofm.bench_real applies the same rule to gwr-cuda. Returns the lower bound used."""
  for lo in (None, 60, 120, 240, 480):
    try:
      arcpy.stats.GWR(
          in_features=tr, dependent_variable="TARGET", model_type="BINARY" if binary else "COUNT" if count else "CONTINUOUS",
          explanatory_variables=feats, output_features=fit_fc, neighborhood_type="NUMBER_OF_NEIGHBORS",
          neighborhood_selection_method="GOLDEN_SEARCH", minimum_number_of_neighbors=lo, local_weighting_scheme="BISQUARE",
          prediction_locations=te, explanatory_variables_to_match=[[f, f] for f in feats],
          output_predicted_features=pred_fc)
      return lo or 30
    except arcpy.ExecuteError:
      if not any(c in arcpy.GetMessages(2) for c in ("110222", "110242")) or lo == 480:
        raise


def nearest_local_model(fit_fc, subset):
  """Prediction from arcpy's fitted local model at the nearest training feature (for points GWR will not
  predict: ERROR 110256, outside the 30% extended extent of the training features)."""
  import numpy as np
  names = [f.name for f in arcpy.ListFields(fit_fc)]
  coef = ["INTRCPT"] + [next(n for n in names if n.startswith("C") and n.endswith("_" + f)) for f in feats]
  tab = np.array([[x, y] + list(c) for (x, y), *c in arcpy.da.SearchCursor(fit_fc, ["SHAPE@XY"] + coef)], float)
  res = []
  for r in subset:
    q = np.array([X0 + UNIT * float(r["x"]), Y0 + UNIT * float(r["y"])])
    b = tab[np.argmin(((tab[:, :2] - q) ** 2).sum(1)), 2:]
    eta = b[0] + sum(bj * float(r[f]) for bj, f in zip(b[1:], feats))
    res.append(1 / (1 + np.exp(-eta)) if binary else float(np.exp(eta)) if count else eta)
  return res


def in_box(subset, ref, pad):
  xs, ys = [float(r["x"]) for r in ref], [float(r["y"]) for r in ref]
  dx, dy = pad * (max(xs) - min(xs)), pad * (max(ys) - min(ys))
  return [r for r in subset if min(xs) - dx <= float(r["x"]) <= max(xs) + dx and min(ys) - dy <= float(r["y"]) <= max(ys) + dy]


out, msgs, fields, neighbors, min_neighbors, n_fallback = [], [], [], [], [], []
for fold in sorted({r["fold"] for r in rows}):
  tr_rows, te_all = [r for r in rows if r["fold"] != fold], [r for r in rows if r["fold"] == fold]
  tr = make_fc(f"tr{fold}", tr_rows)
  fit_fc, pred_fc = os.path.join(gdb, f"gwr{fold}"), os.path.join(gdb, f"pred{fold}")
  # ERROR 110256: predict inside the extent (15% pad per side, then none); the rest use nearest_local_model
  for pad in (None, 0.15, 0.0):
    te_rows = te_all if pad is None else in_box(te_all, tr_rows, pad)
    te = make_fc(f"te{fold}", te_rows)
    try:
      lo = gwr(tr, te, fit_fc, pred_fc)
      break
    except arcpy.ExecuteError:
      if "110256" not in arcpy.GetMessages(2) or pad == 0.0:
        raise
  min_neighbors.append(lo)
  inside = {r["row"] for r in te_rows}
  rest = [r for r in te_all if r["row"] not in inside]
  n_fallback.append(len(rest))
  for r, p in zip(rest, nearest_local_model(fit_fc, rest)):
    out.append([int(r["row"]), fold, "GWR", "" if binary else p, p if binary else ""])
  m = arcpy.GetMessages()
  msgs.append(m)
  hit = re.search(r"Number of Neighbors\s+(\d+)", m)
  neighbors.append(int(hit.group(1)) if hit else None)
  fields = [f.name for f in arcpy.ListFields(pred_fc)]
  # binary: the predicted probability of class 1; continuous: the predicted value
  pf = next((f for f in (["PROB_1", "PROBABILITY", "PRED_PROB"] if binary else ["PREDICTED"]) if f in fields), None)
  if pf is None:
    raise RuntimeError(f"no prediction field in {fields}")
  if "ROWID" in fields:
    cur = arcpy.da.SearchCursor(pred_fc, ["ROWID", pf])
  else:  # the output may keep only SOURCE_ID (OID of the prediction location), as Forest does
    rowid = dict(arcpy.da.SearchCursor(te, ["OID@", "ROWID"]))
    cur = ((rowid[s], p) for s, p in arcpy.da.SearchCursor(pred_fc, ["SOURCE_ID", pf]))
  for rid, p in cur:
    out.append([rid, fold, "GWR", "" if binary else p, p if binary else ""])

with open(os.path.join(outdir, "predictions.csv"), "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["row", "fold", "model", "predicted", "prob_1"])
  w.writerows(out)
json.dump({"arcgis": arcpy.GetInstallInfo()["Version"], "features": feats, "binary": binary, "neighbors": neighbors, "min_neighbors": min_neighbors, "n_nearest_local_model": n_fallback,
           "prediction_field": pf, "last_fields": fields, "messages": msgs[-1:]},
          open(os.path.join(outdir, "meta.json"), "w"), indent=1)
print("done", len(out))
