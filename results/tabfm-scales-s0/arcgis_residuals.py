"""Run inside the ArcGIS Pro Python environment after copying the GPU host predictions."""
import importlib.util
import shutil
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
spec = importlib.util.spec_from_file_location("tobler_moran", repo / "arcpy/tobler_moran.py")
moran = importlib.util.module_from_spec(spec)
spec.loader.exec_module(moran)
(root / "moran").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
  stage = Path(tmp)
  for method in ("gwr", "control", "scales"):
    (stage / method).mkdir()
  for name in ("clearwater_binary", "election_binary", "places_continuous", "pm25_continuous",
               "sdoh_continuous", "seattle_continuous"):
    case = repo / "results/arcpy_cases" / (name + "_s0.csv")
    dest = root / "moran" / (case.stem + ".json")
    if dest.exists():
      continue
    if not all((root / "evaluation" / m / (case.stem + "-context.npz")).exists()
               for m in ("control", "scales")):
      continue
    shutil.copyfile(repo / "results/arcpy" / ("gwr_" + name) / "predictions.csv", stage / "gwr" / case.name)
    for method in ("control", "scales"):
      for suffix in (".json", ".csv"):
        path = root / "evaluation" / method / case.with_suffix(suffix).name
        shutil.copyfile(path, stage / method / path.name)
    moran.run(case, stage, stage / dest.name, methods=("gwr", "control", "scales"))
    shutil.copyfile(stage / dest.name, dest)
    print(case.stem, flush=True)
