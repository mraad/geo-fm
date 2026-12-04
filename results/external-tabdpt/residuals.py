"""Run with ArcGIS Pro Python after scoring the named external cases."""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("moran",root.parents[1]/"arcpy/tobler_moran.py")
moran = importlib.util.module_from_spec(spec)
spec.loader.exec_module(moran)
dest = root/"moran"
dest.mkdir(exist_ok=True)
for name in sys.argv[1:]:
  case = root/"cases"/(name+"_s0.csv")
  with tempfile.TemporaryDirectory() as tmp:
    stage = Path(tmp)
    for method in ("gwr","hybrid"):
      (stage/method).mkdir()
    shutil.copyfile(root/"arcpy"/("gwr_"+name)/"predictions.csv",stage/"gwr"/case.name)
    shutil.copyfile(root/"scored"/case.name,stage/"hybrid"/case.name)
    (stage/"hybrid"/case.with_suffix(".json").name).write_text(json.dumps(
        {"case_sha256":(root/"arcpy"/("gwr_"+name)/"case.sha256").read_text()}))
    moran.run(case,stage,dest/(name+".json"),methods=("hybrid","gwr"))
