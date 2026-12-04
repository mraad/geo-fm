"""arcpy Forest-based and Boosted Classification and Regression on spatial CV folds. Runs on WinVM.

python run_forest.py CASE.csv OUTDIR

CASE.csv columns: row, x, y, X1..Xp, target, fold, task (task = continuous | binary in every row).
For each fold and model type (FOREST-BASED, GRADIENT_BOOSTED) the tool trains on the
other folds and predicts this fold. Explanatory variables are X1..Xp plus x and y.
Writes OUTDIR/predictions.csv (row, fold, model, predicted, prob_1) and OUTDIR/meta.json.
"""

import csv
import json
import os
import sys

import arcpy

src, outdir = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(outdir, exist_ok=True)
arcpy.env.overwriteOutput = True
gdb = os.path.join(outdir, "work.gdb")
if not arcpy.Exists(gdb):
  arcpy.management.CreateFileGDB(outdir, "work.gdb")

rows = list(csv.DictReader(open(src)))
feats = [c for c in rows[0] if c.startswith("X") and c[1:].isdigit()] + ["x", "y"]
binary = rows[0]["task"] == "binary"
sr = arcpy.SpatialReference(32633)
UNIT, X0, Y0 = 1000.0, 500000.0, 5000000.0


def make_fc(name, subset):
  fc = os.path.join(gdb, name)
  arcpy.management.CreateFeatureclass(gdb, name, "POINT", spatial_reference=sr)
  arcpy.management.AddField(fc, "ROWID", "LONG")
  for f in feats:
    arcpy.management.AddField(fc, f, "DOUBLE")
  arcpy.management.AddField(fc, "TARGET", "TEXT" if binary else "DOUBLE")
  with arcpy.da.InsertCursor(fc, ["SHAPE@XY", "ROWID"] + feats + ["TARGET"]) as cur:
    for r in subset:
      xy = (X0 + UNIT * float(r["x"]), Y0 + UNIT * float(r["y"]))
      t = str(int(float(r["target"]))) if binary else float(r["target"])
      cur.insertRow([xy, int(r["row"])] + [float(r[f]) for f in feats] + [t])
  return fc


out, msgs, fields = [], [], []
for fold in sorted({r["fold"] for r in rows}):
  tr = make_fc(f"tr{fold}", [r for r in rows if r["fold"] != fold])
  te = make_fc(f"te{fold}", [r for r in rows if r["fold"] == fold])
  for model in ("FOREST-BASED", "GRADIENT_BOOSTED"):
    pred_fc = os.path.join(gdb, f"pred{fold}_{model[0]}")
    arcpy.stats.Forest(
        prediction_type="PREDICT_FEATURES", in_features=tr, variable_predict="TARGET",
        treat_variable_as_categorical="CATEGORICAL" if binary else "NUMERIC",
        explanatory_variables=[[f, "false"] for f in feats], features_to_predict=te, output_features=pred_fc,
        explanatory_variable_matching=[[f, f] for f in feats], number_of_trees=100, percentage_for_training=0,
        model_type=model, include_probabilities="ALL_PROBABILITIES" if binary else None)
    msgs.append(arcpy.GetMessages())
    fields = [f.name for f in arcpy.ListFields(pred_fc)]
    # The output keeps only SOURCE_ID (the OID of the predicted feature), so map it back to ROWID.
    rowid = dict(arcpy.da.SearchCursor(te, ["OID@", "ROWID"]))
    if binary:
      # PROB_01 / PROB_02 follow the sorted labels "0", "1"; check against PRED_PROB of predicted "1" rows.
      for sid, p, pp, p1 in arcpy.da.SearchCursor(pred_fc, ["SOURCE_ID", "PREDICTED", "PRED_PROB", "PROB_02"]):
        if p == "1" and abs(pp - p1) > 1e-9:
          raise RuntimeError(f"PROB_02 is not class 1 at SOURCE_ID {sid}")
        out.append([rowid[sid], fold, model, p, p1])
    else:
      for sid, p in arcpy.da.SearchCursor(pred_fc, ["SOURCE_ID", "PREDICTED"]):
        out.append([rowid[sid], fold, model, p, ""])

with open(os.path.join(outdir, "predictions.csv"), "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["row", "fold", "model", "predicted", "prob_1"])
  w.writerows(out)
json.dump({"arcgis": arcpy.GetInstallInfo()["Version"], "features": feats, "binary": binary,
           "last_fields": fields, "messages": msgs[-2:]}, open(os.path.join(outdir, "meta.json"), "w"), indent=1)
print("done", len(out))
