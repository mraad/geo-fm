"""Audit training residuals, apply the fixed correction and score held-out rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geofm.bench_residual import correction

root = Path(__file__).resolve().parent
name = "california_continuous_s0"
scores = []
for scheme in ("external","contiguous"):
  prior = root.parent / (scheme+"-tabdpt")
  case = prior/"cases"/(name+".csv")
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  arc = prior/"arcpy/gwr_california_continuous"
  assert digest == (arc/"case.sha256").read_text().strip()
  assert digest == json.loads((prior/"model"/(name+".json")).read_text())["case_sha256"]
  data = pd.read_csv(case)
  keys = ["row","fold"]
  outer = data.merge(pd.read_csv(prior/"model"/case.name)[keys+["prediction"]],on=keys,validate="one_to_one")
  outer = outer.merge(pd.read_csv(arc/"predictions.csv")[keys+["predicted"]],on=keys,validate="one_to_one")
  assert len(outer) == len(data) == 10000
  outer = outer.rename(columns={"prediction":"frozen","predicted":"gwr"})
  for fold,test in outer.groupby("fold"):
    train = outer[outer.fold != fold]
    src = root/"inner"/scheme/f"outer{fold}.csv"
    record = json.loads(src.with_suffix(".json").read_text())
    assert record == dict(outer=fold,n=len(train),case_sha256=digest)
    obs = pd.read_csv(src)
    ref = train.merge(obs,on=keys,validate="one_to_one")
    assert len(ref) == len(train) == len(obs) and not set(ref.row).intersection(test.row)
    np.testing.assert_allclose(ref.target-ref.inner_prediction,ref.residual,atol=1e-7,rtol=0)
    outer.loc[test.index,"adjustment"] = correction(ref[["x","y"]].to_numpy(),
        ref.residual.to_numpy(),test[["x","y"]].to_numpy())
  outer["prediction"] = outer.frozen + outer.adjustment
  assert np.isfinite(outer.prediction).all()
  dest = root/scheme
  dest.mkdir(exist_ok=True)
  outer[keys+["target","frozen","gwr","adjustment","prediction"]].to_csv(dest/case.name,index=False)
  (dest/(name+".json")).write_text(json.dumps({"case_sha256":digest},indent=2)+"\n")
  for fold,g in [("Pooled",outer),*outer.groupby("fold")]:
    scores.append(dict(scheme=scheme,fold=fold,n=len(g),
        **{m:(g.target-g[m]).abs().mean() for m in ("frozen","gwr","prediction")},
        mean_adjustment=g.adjustment.mean()))
table=pd.DataFrame(scores)
table.to_csv(root/"scores.csv",index=False)
print(table.round(2).to_string(index=False))
