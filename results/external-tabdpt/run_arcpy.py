"""Run from ArcGIS Pro Python on Windows. Keep the geodatabase on local disk."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

default_root = Path(__file__).resolve().parent
script = default_root.parents[1]/"arcpy/run_gwr.py"


def run(name, root):
  src = root/"cases"/(name+"_s0.csv")
  dest = root/"arcpy"/("gwr_"+name)
  dest.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as work:
    work = Path(work)
    case = work/src.name
    shutil.copyfile(src,case)
    with (dest/"run.log").open("w") as log:
      subprocess.run([sys.executable,str(script),str(case),str(work/"fit")],stdout=log,stderr=subprocess.STDOUT,check=True)
    for f in ["meta.json","predictions.csv"]:
      shutil.copyfile(work/"fit"/f,dest/f)
    (dest/"case.sha256").write_text(hashlib.sha256(case.read_bytes()).hexdigest())
  print(name, "complete", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--root", type=Path, default=default_root)
  parser.add_argument("cases", nargs="*")
  args = parser.parse_args()
  names = args.cases or ["ecuador_binary","meuse_continuous","chicago_binary","california_continuous"]
  with ThreadPoolExecutor(max_workers=2) as pool:
    futures = [pool.submit(run,name,args.root) for name in names]
    for future in futures:
      future.result()
