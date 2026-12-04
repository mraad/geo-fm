"""Verify inner evidence and score the selected weights on untouched outer regions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geofm.bench_nested_blend import select_weight
from geofm.bench_tobler import score

root = Path(__file__).resolve().parent
prior = root.parent / "contiguous-tabdpt"
scores = []
for case in sorted((prior/"cases").glob("*_binary_s0.csv")):
  name = case.stem.removesuffix("_s0")
  digest = hashlib.sha256(case.read_bytes()).hexdigest()
  arc = prior/"arcpy"/("gwr_"+name)
  assert digest == (arc/"case.sha256").read_text().strip()
  assert digest == json.loads((prior/"model"/case.with_suffix(".json").name).read_text())["case_sha256"]
  data = pd.read_csv(case)
  keys = ["row","fold"]
  rows = data[keys+["target"]].merge(pd.read_csv(prior/"scored"/case.name),on=keys,validate="one_to_one")
  reference = rows.merge(pd.read_csv(arc/"predictions.csv")[keys+["prob_1"]],on=keys,validate="one_to_one")
  assert len(data) == len(rows) == len(reference)
  np.testing.assert_allclose(reference.gwr,reference.prob_1,atol=1e-12,rtol=0)
  rows = rows.rename(columns={"prediction":"fixed"})
  np.testing.assert_allclose(rows.fixed,0.1*rows.foundation+0.9*rows.spatial,atol=1e-12,rtol=0)
  for fold, group in rows.groupby("fold"):
    stem = f"{case.stem}-outer{fold}"
    inner = pd.read_csv(root/"inner"/(stem+".csv"))
    record = json.loads((root/"inner"/(stem+".json")).read_text())
    eligible = rows[rows.fold != fold][keys+["target"]]
    assert len(inner.merge(eligible,on=keys+["target"],validate="one_to_one")) == len(inner) == len(eligible) == record["n_inner"]
    weight, losses = select_weight(inner)
    assert weight == record["weight"] and record["outer"] == fold and record["case_sha256"] == digest
    np.testing.assert_allclose(losses,record["log_loss_by_percent"],rtol=1e-10)
    rows.loc[group.index,"weight"] = weight
    rows.loc[group.index,"learned"] = (1-weight)*group.foundation + weight*group.spatial
  rows.to_csv(root/case.name,index=False)
  for region,group in [("Pooled",rows),*[(("South","Middle","North")[f],g) for f,g in rows.groupby("fold")]]:
    values = {m:score(True,group.target,group[m]) for m in ("gwr","foundation","spatial","fixed","learned")}
    scores.append(dict(case=name,region=region,n=len(group),weight=group.weight.iloc[0] if region!="Pooled" else None,
                       **values,delta_fixed=values["learned"]-values["fixed"],delta_gwr=values["learned"]-values["gwr"]))
table = pd.DataFrame(scores)
table.to_csv(root/"scores.csv",index=False)
print(table.round(5).to_string(index=False))
