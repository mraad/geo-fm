"""Minimal reproduction: arcpy.stats.GWR (BINARY, GOLDEN_SEARCH) kills Python with
"Fatal Python error: _PyThreadState_Attach: non-NULL old thread state".

Run in the ArcGIS Pro Python environment, from this folder:
  python repro.py golden       # GOLDEN_SEARCH, minimum 240 neighbors: crashes
  python repro.py manual       # USER_DEFINED, 240 neighbors: control
  python repro.py golden 480   # GOLDEN_SEARCH from another minimum (default 240)

gwr_crash_data.csv: 2,508 points; x, y in km; X1..X31 explanatory variables; target 0/1.
"""

import csv
import os
import sys

import arcpy

mode = sys.argv[1] if len(sys.argv) > 1 else "golden"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 240
here = os.path.dirname(os.path.abspath(__file__))
arcpy.env.overwriteOutput = True
gdb = os.path.join(here, "repro.gdb")
if not arcpy.Exists(gdb):
  arcpy.management.CreateFileGDB(here, "repro.gdb")

rows = list(csv.DictReader(open(os.path.join(here, "gwr_crash_data.csv"))))
feats = [c for c in rows[0] if c.startswith("X")]
fc = os.path.join(gdb, "pts")
arcpy.management.CreateFeatureclass(gdb, "pts", "POINT", spatial_reference=arcpy.SpatialReference(32633))
for f in feats:
  arcpy.management.AddField(fc, f, "DOUBLE")
arcpy.management.AddField(fc, "TARGET", "SHORT")
with arcpy.da.InsertCursor(fc, ["SHAPE@XY"] + feats + ["TARGET"]) as cur:
  for r in rows:
    cur.insertRow([(500000 + 1000 * float(r["x"]), 5000000 + 1000 * float(r["y"]))] + [float(r[f]) for f in feats] + [int(r["target"])])

print(arcpy.GetInstallInfo()["Version"], sys.version.split()[0], mode, k, len(rows), "points", len(feats), "variables", flush=True)
kw = dict(neighborhood_selection_method="GOLDEN_SEARCH", minimum_number_of_neighbors=k) if mode == "golden" else \
     dict(neighborhood_selection_method="USER_DEFINED", number_of_neighbors=k)
arcpy.stats.GWR(in_features=fc, dependent_variable="TARGET", model_type="BINARY", explanatory_variables=feats,
                output_features=os.path.join(gdb, f"gwr_{mode}_{k}"), neighborhood_type="NUMBER_OF_NEIGHBORS",
                local_weighting_scheme="BISQUARE", **kw)
print("finished without a crash", flush=True)
