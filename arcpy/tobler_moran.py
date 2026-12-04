"""Run with ArcGIS Pro Python: tobler_moran.py CASE.csv PREDICTIONS_DIR OUTPUT.json [METHOD ...]."""
from contextlib import ExitStack
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import arcpy
import numpy as np
import pandas as pd


def run(case, predictions, dest, methods=("base", "prior", "distance", "both", "gwr")):
  frame = pd.read_csv(case)
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  metrics = {}
  with tempfile.TemporaryDirectory() as temp, ExitStack() as cleanup:
    cleanup.callback(arcpy.management.ClearWorkspaceCache)
    gdb = arcpy.management.CreateFileGDB(temp, "moran.gdb").getOutput(0)
    fc = arcpy.management.CreateFeatureclass(gdb, "samples", "POINT", spatial_reference=arcpy.SpatialReference(32633)).getOutput(0)
    arcpy.management.AddField(fc, "CASE_ID", "LONG")
    arcpy.management.AddField(fc, "RESID", "DOUBLE")
    with arcpy.da.InsertCursor(fc, ["SHAPE@XY", "CASE_ID"]) as cur:
      for r in frame.itertuples():
        cur.insertRow([(500000 + 1000*r.x, 5000000 + 1000*r.y), r.row])
    swm = str(Path(temp) / "knn8.swm")
    arcpy.stats.GenerateSpatialWeightsMatrix(fc, "CASE_ID", swm, "K_NEAREST_NEIGHBORS", Number_of_Neighbors=8)
    for method in methods:
      path = predictions / method / (case.stem + ".csv")
      p = pd.read_csv(path)
      if method == "gwr":
        p["prediction"] = p.prob_1 if frame.task.iloc[0] == "binary" else p.predicted
      elif json.loads(path.with_suffix(".json").read_text())["case_sha256"] != digest:
        raise ValueError(f"Case digest mismatch for {path}")
      merged = frame.merge(p[["row", "fold", "prediction"]], on=["row", "fold"], validate="one_to_one")
      if len(merged) != len(frame) or len(p) != len(frame) or not np.isfinite(merged.prediction).all():
        raise ValueError(f"Incomplete predictions in {path}")
      residual = (merged.target - merged.prediction).set_axis(merged.row)
      with arcpy.da.UpdateCursor(fc, ["CASE_ID", "RESID"]) as cur:
        for rid, _ in cur:
          cur.updateRow([rid, float(residual.loc[rid])])
      stat = arcpy.stats.SpatialAutocorrelation(fc, "RESID", "NO_REPORT", "GET_SPATIAL_WEIGHTS_FROM_FILE",
                                                "EUCLIDEAN_DISTANCE", "ROW", None, swm)
      metrics[method] = dict(I=float(stat[0]), z=float(stat[1]), p=float(stat[2]))
      del stat
  dest.write_text(json.dumps(dict(case_sha256=digest, arcgis=arcpy.GetInstallInfo()["Version"],
                                  neighbors=8, metrics=metrics), indent=2))


if __name__ == "__main__":
  paths = [Path(arg) for arg in sys.argv[1:4]]
  if sys.argv[4:]:
    run(*paths, methods=sys.argv[4:])
  else:
    run(*paths)
