"""Prepare the four locked external tests from original files in data/cache/external."""
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from pyproj import Transformer

from geofm.data import block_folds

cache = Path("data/cache/external")
out = Path("results/external-tabdpt/cases")
out.mkdir(parents=True, exist_ok=True)
manifest = {}


def write(name, source, d, features, target, binary, epsg, raw, river=False):
  d = d.dropna(subset=["x", "y", target, *features]).copy()
  raw_xy = d[["x", "y"]].to_numpy()
  xy = (raw_xy - raw_xy.mean(axis=0)) / 1000
  fold = (pd.qcut(d.y, 5, labels=False).to_numpy() if river else block_folds(xy, seed=0))
  case = pd.DataFrame(dict(row=d.index.astype(int), x=xy[:, 0], y=xy[:, 1], fold=fold,
                           target=d[target].to_numpy(), task="binary" if binary else "continuous"))
  for j, f in enumerate(features, 1):
    case[f"X{j}"] = d[f].to_numpy()
  assert set(fold) == set(range(5)) and case.row.is_unique and case.groupby(["x","y"]).fold.nunique().max() == 1
  path = out / (name + "_s0.csv")
  case.to_csv(path, index=False)
  manifest[name] = dict(source=source, source_sha256=hashlib.sha256((cache/source).read_bytes()).hexdigest(),
                        case_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), epsg=epsg, source_rows=raw,
                        rows=len(case), features=features, target=target, folds=case.fold.value_counts().sort_index().to_dict(),
                        positives=int(case.target.sum()) if binary else None)


e = pyreadr.read_r(str(cache/"ecuador.rda"))["ecuador"].reset_index(drop=True)
assert set(e.slides) == {"TRUE","FALSE"}
e["slide"] = e.slides.eq("TRUE").astype(int)
write("ecuador_binary","ecuador.rda",e,["slope","hcurv","vcurv","log.carea"],"slide",True,32717,len(e))
m = pyreadr.read_r(str(cache/"meuse.rda"))["meuse"].reset_index(drop=True)
write("meuse_continuous","meuse.rda",m,["elev","dist.m"],"zinc",False,28992,len(m),river=True)

with tarfile.open(cache/"cal_housing.tgz") as archive:
  c = pd.read_csv(archive.extractfile("CaliforniaHousing/cal_housing.data"), header=None,
                  names="lon lat age rooms beds pop households income value".split())
raw = len(c)
c = c.sample(10000, random_state=0).sort_index().copy()
for col in ["rooms","beds","pop"]:
  c["avg_" + col] = c[col] / c.households
c["x"], c["y"] = Transformer.from_crs(4326,3310,always_xy=True).transform(c.lon,c.lat)
write("california_continuous","cal_housing.tgz",c,["income","age","avg_rooms","avg_beds","pop","avg_pop"],"value",False,3310,raw)

h = pd.read_csv(cache/"chicago.csv").set_index("inspection_id")
raw = len(h)
h = h[h.results.isin(["Pass","Pass w/ Conditions","Fail"]) & h.license_.gt(0)].dropna().copy()
h = h.sort_values(["inspection_date","inspection_id"]).drop_duplicates("license_").drop_duplicates(["latitude","longitude"])
h["risk_level"] = pd.to_numeric(h.risk.str.extract(r"Risk (\d)",expand=False))
h["restaurant"] = h.facility_type.str.strip().str.lower().eq("restaurant").astype(int)
h["month"] = pd.to_datetime(h.inspection_date).dt.month
h["fail"] = h.results.eq("Fail").astype(int)
h["x"], h["y"] = Transformer.from_crs(4326,32616,always_xy=True).transform(h.longitude,h.latitude)
write("chicago_binary","chicago.csv",h,["restaurant","risk_level","month"],"fail",True,32616,raw)
(out.parent/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
