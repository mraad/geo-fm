"""Score paired predictions and rebuild the results section of the report."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geofm.bench_spatial_logit import run

root = Path(__file__).resolve().parent
old = pd.read_csv(root.parent / "external-tabdpt/summary.csv").set_index("case")
manifest = json.loads((root / "manifest.json").read_text())
dest = root / "scored"
dest.mkdir(exist_ok=True)
rows, summaries = [], []
regions = {0: "South", 1: "Middle", 2: "North"}
def median_distance(frame):
  xy = frame[["x","y"]].to_numpy(dtype=float)
  distances = np.empty(len(xy))
  for fold in frame.fold.unique():
    test = (frame.fold == fold).to_numpy()
    distances[test] = cKDTree(xy[~test]).query(xy[test])[0]
  return float(np.median(distances))


for case in sorted((root / "cases").glob("*.csv")):
  name = case.stem.removesuffix("_s0")
  arc = root / "arcpy" / ("gwr_" + name)
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  assert digest == manifest[name]["case_sha256"] == (arc / "case.sha256").read_text().strip()
  src = pd.read_csv(root.parent / "external-tabdpt/cases" / case.name, dtype=str)
  data = pd.read_csv(case, dtype=str)
  pd.testing.assert_frame_equal(src.drop(columns="fold"), data.drop(columns="fold"))
  metrics = run(case,root/"model",dest,True,0.9)
  meta = json.loads((arc/"meta.json").read_text())
  assert meta["arcgis"] == "3.8.1" and len(meta["n_nearest_local_model"]) == 3
  for m in metrics:
    m["region"] = regions.get(m["fold"], "Pooled")
    m["difference"] = m["prediction"] - m["gwr"]
    m["fallback"] = sum(meta["n_nearest_local_model"]) if m["fold"] == "all" else meta["n_nearest_local_model"][int(m["fold"])]
  rows.extend(metrics)
  pooled, *bands = metrics
  worst = max(bands,key=lambda m:m["prediction"])
  gap = max(bands,key=lambda m:m["difference"])
  assert pooled["n"] == sum(m["n"] for m in bands)
  summaries.append(dict(case=name,previous=old.at[name,"hybrid"], candidate=pooled["prediction"],gwr=pooled["gwr"],
                        wins=sum(m["difference"]<0 for m in bands),worst_region=worst["region"],
                        worst_error=worst["prediction"],gwr_same_region=worst["gwr"],
                        max_gap_region=gap["region"],max_gap=gap["difference"], fallback=pooled["fallback"], median_km=median_distance(data),
                        original_median_km=median_distance(src)))

pd.DataFrame(rows).to_csv(dest/"scores.csv",index=False)
s = pd.DataFrame(summaries)
s.to_csv(root/"summary.csv",index=False)
p = root/"README.md"
intro = p.read_text().split("## Results")[0].rstrip()
lines = ["## Results", "", f"The fixed candidate beat ArcPy GWR on {int((s.candidate<s.gwr).sum())} of four pooled datasets and {s.wins.sum()} of twelve regions. Each dataset originally had lower pooled error than GWR in the five-fold test.",
         "", "| Case | Original candidate | Contiguous candidate | Contiguous GWR | Regions won / 3 |",
         "| --- | ---: | ---: | ---: | ---: |"]
for m in s.itertuples():
  lines.append(f"| {m.case} | {m.previous:,.5f} | {m.candidate:,.5f} | {m.gwr:,.5f} | {m.wins} |")
lines += ["", "## Worst regional errors", "", "| Case | Region with highest candidate error | Candidate error | GWR in that region | Region with largest difference | Candidate minus GWR there |",
          "| --- | --- | ---: | ---: | --- | ---: |"]
for m in s.itertuples():
  lines.append(f"| {m.case} | {m.worst_region} | {m.worst_error:,.5f} | {m.gwr_same_region:,.5f} | {m.max_gap_region} | {m.max_gap:+,.5f} |")
lines += ["", "California MAE is in dollars and Meuse MAE is in mg/kg. Chicago and Ecuador use binary log loss. Comparisons with the original split reflect both larger test regions and fewer training rows. These are geographic stress tests on the same observations.", "",
          "For sites outside the ArcPy prediction extent, the existing benchmark applies the nearest local coefficients fitted by ArcPy. The fold scores record the number of such predictions. The plain foundation model and the local-only classifier are included as controls. [Scores for every region](scored/scores.csv) · [Pooled results and fallback counts](summary.csv) · [ArcPy logs](arcpy/)", "",
          "## Reproduction", "", "Run `make_cases.py` in this directory. Point the external benchmark’s `run_arcpy.py --root` at this directory in ArcGIS Pro Python. Use `python -m geofm.bench_tabdpt TASK OUTPUT CASE.csv` for each case with the original GPU host environment and the same cached weights. Put its outputs in `model/`. Run `PYTHONPATH=. .venv/bin/python results/contiguous-tabdpt/summarize.py` from the repository root."]
lines += ["", "## Distance to the nearest training observation", "",
          "| Case | Original median (km) | Contiguous median (km) | ArcPy fallback sites |",
          "| --- | ---: | ---: | ---: |"]
for m in s.itertuples():
  lines.append(f"| {m.case} | {m.original_median_km:.3f} | {m.median_km:.3f} | {m.fallback} |")
p.write_text(intro+"\n\n"+"\n".join(lines)+"\n")
print(s.to_string(index=False))
