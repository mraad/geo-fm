"""Run run_gwr.py and run_forest.py over every case CSV. Runs on WinVM with ArcGIS Pro's Python.

python run_all.py CASES_DIR OUT_DIR [NAME_FILTER]

Case files are <dataset>_<task>_s<seed>.csv (geofm.bench --write-arcpy-cases). Output folders follow
results/arcpy/: <tool>_<dataset>_<task> for seed 0, <tool>_<dataset>_<task>_s<seed> otherwise.
Skips folders that already hold predictions.csv (so saved runs, such as the first Forest seed-0 runs, are never redone).
"""

import glob
import os
import subprocess
import sys

cases, out = sys.argv[1], sys.argv[2]
flt = sys.argv[3] if len(sys.argv) > 3 else ""
here = os.path.dirname(os.path.abspath(__file__))
for path in sorted(glob.glob(os.path.join(cases, "*.csv"))):
  stem = os.path.basename(path)[:-4]
  if flt not in stem:
    continue
  case, seed = stem.rsplit("_s", 1)
  for tool in ("gwr", "forest"):
    dest = os.path.join(out, f"{tool}_{case}" + ("" if seed == "0" else f"_s{seed}"))
    if os.path.exists(os.path.join(dest, "predictions.csv")):
      continue
    r = subprocess.run([sys.executable, os.path.join(here, f"run_{tool}.py"), path, dest], capture_output=True, text=True)
    print(tool, stem, r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:], flush=True)
