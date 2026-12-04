"""Keep source rows intact and assign whole geographic bands to folds."""
import hashlib
import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent
source = root.parent / "external-tabdpt"
inputs = json.loads((source / "manifest.json").read_text())
manifest = {}
for path in sorted((source / "cases").glob("*.csv")):
  name = path.stem.removesuffix("_s0")
  assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs[name]["case_sha256"]
  case = pd.read_csv(path, dtype=str)
  cutoffs = case.y.astype(float).quantile([1/3, 2/3]).to_list()
  case["fold"] = pd.cut(case.y.astype(float), [-float("inf"), *cutoffs, float("inf")], labels=False)
  assert set(case.fold) == {0, 1, 2} and case.groupby(["x","y"]).fold.nunique().max() == 1
  out = root / "cases" / path.name
  case.to_csv(out, index=False)
  manifest[name] = dict(source_sha256=inputs[name]["case_sha256"],
                        case_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                        centered_northing_cutoffs_km=cutoffs, rows=case.fold.value_counts().sort_index().to_dict())
(root / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
