"""Run with ArcGIS Pro Python after score.py on the same files."""
import importlib.util
import shutil
import tempfile
from pathlib import Path

root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("moran",root.parents[1]/"arcpy/tobler_moran.py")
moran=importlib.util.module_from_spec(spec)
spec.loader.exec_module(moran)
for scheme in ("external","contiguous"):
  prior=root.parent/(scheme+"-tabdpt")
  case=prior/"cases/california_continuous_s0.csv"
  with tempfile.TemporaryDirectory() as work:
    stage=Path(work)
    for method,source in (("corrected",root/scheme),("frozen",prior/"model")):
      (stage/method).mkdir()
      for ext in (".csv",".json"):
        shutil.copyfile(source/case.with_suffix(ext).name,stage/method/case.with_suffix(ext).name)
    (stage/"gwr").mkdir()
    shutil.copyfile(prior/"arcpy/gwr_california_continuous/predictions.csv",stage/"gwr"/case.name)
    moran.run(case,stage,root/scheme/"moran.json",methods=("frozen","corrected","gwr"))
