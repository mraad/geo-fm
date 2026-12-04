"""Run arcpy Emerging Hot Spot Analysis on a cube CSV. Runs on Windows with ArcGIS Pro (WinVM).

python run_ehsa.py CUBE.csv OUTDIR DISTANCE TIME_STEP

CUBE.csv columns: loc, x, y, t, value (t = 0..T-1, monthly steps from 2020-01-01).
Writes OUTDIR/ehsa_locations.csv (one row per location, every output field),
OUTDIR/ehsa_bins.csv (per-bin Gi* z, p and bin category from the cube netCDF), and
OUTDIR/ehsa_meta.json (tool messages, ArcGIS version, netCDF variable names).
"""

import csv
import datetime as dt
import json
import os
import sys

import arcpy
import netCDF4
import numpy as np

src, outdir, distance, time_step = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(outdir, exist_ok=True)
arcpy.env.overwriteOutput = True
gdb = os.path.join(outdir, "work.gdb")
if not arcpy.Exists(gdb):
  arcpy.management.CreateFileGDB(outdir, "work.gdb")
fc = os.path.join(gdb, "pts")
# Grid units -> metres in UTM 33N (one unit = 1 km); the cube tools need a projected CRS.
UNIT, X0, Y0 = 1000.0, 500000.0, 5000000.0
arcpy.management.CreateFeatureclass(gdb, "pts", "POINT", spatial_reference=arcpy.SpatialReference(32633))
for name, kind in (("LOC", "LONG"), ("T", "DATE"), ("VALUE", "DOUBLE")):
  arcpy.management.AddField(fc, name, kind)

with open(src) as f, arcpy.da.InsertCursor(fc, ["SHAPE@XY", "LOC", "T", "VALUE"]) as cur:
  for r in csv.DictReader(f):
    t = int(r["t"])
    when = dt.datetime(2020 + t // 12, t % 12 + 1, 1)
    cur.insertRow(((X0 + UNIT * float(r["x"]), Y0 + UNIT * float(r["y"])), int(r["loc"]), when, float(r["value"])))

cube = os.path.join(outdir, "cube.nc")
arcpy.stpm.CreateSpaceTimeCubeDefinedLocations(
    in_features=fc, output_cube=cube, location_id="LOC", temporal_aggregation="NO_TEMPORAL_AGGREGATION",
    time_field="T", time_step_interval="1 Months", time_step_alignment="START_TIME", variables="VALUE ZEROS")
msgs = [arcpy.GetMessages()]
with netCDF4.Dataset(cube) as ds:
  var = next(v for v in ds.variables if v.upper().startswith("VALUE"))  # the tool renames it (e.g. VALUE_NONE_ZEROS)
out_fc = os.path.join(gdb, "ehsa")
arcpy.stpm.EmergingHotSpotAnalysis(
    in_cube=cube, analysis_variable=var, output_features=out_fc, neighborhood_distance=f"{float(distance) * UNIT} Meters",
    neighborhood_time_step=time_step, conceptualization_of_spatial_relationships="FIXED_DISTANCE",
    define_global_window="ENTIRE_CUBE")
msgs.append(arcpy.GetMessages())

fields = [f.name for f in arcpy.ListFields(out_fc) if f.type not in ("Geometry", "OID")]
with open(os.path.join(outdir, "ehsa_locations.csv"), "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["X", "Y"] + fields)
  for row in arcpy.da.SearchCursor(out_fc, ["SHAPE@X", "SHAPE@Y"] + fields):
    w.writerow([(row[0] - X0) / UNIT, (row[1] - Y0) / UNIT] + list(row[2:]))

ds = netCDF4.Dataset(cube)
names = list(ds.variables)
cols = [v for v in names if ds.variables[v].ndim >= 2]
with open(os.path.join(outdir, "ehsa_bins.csv"), "w", newline="") as f:
  w = csv.writer(f)
  arrays = {v: np.asarray(ds.variables[v][:]) for v in cols}
  shape = {v: a.shape for v, a in arrays.items()}
  flat = {v: a.reshape(-1) for v, a in arrays.items() if a.size == next(iter(arrays.values())).size}
  w.writerow(["index"] + list(flat))
  for i in range(next(iter(flat.values())).size):
    w.writerow([i] + [flat[v][i] for v in flat])
dims = {v: list(ds.variables[v].dimensions) for v in names}
loc_ids = np.asarray(ds.variables["location_id"][:]).tolist() if "location_id" in names else None
ds.close()
json.dump({"arcgis": arcpy.GetInstallInfo()["Version"], "messages": msgs, "variables": dims,
           "shapes": {k: list(v) for k, v in shape.items()}, "location_id": loc_ids},
          open(os.path.join(outdir, "ehsa_meta.json"), "w"), indent=1, default=str)
print("done", out_fc)
