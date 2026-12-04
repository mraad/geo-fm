"""Frozen TabFM and TabPFN-3.5 evaluation on shared ArcPy folds."""
import argparse
from pathlib import Path

import numpy as np

from geofm.bench_tobler import evaluate


def estimator(name, binary):
  if name == "tabpfn35":
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    cls = TabPFNClassifier if binary else TabPFNRegressor
    return cls.create_default_for_version(ModelVersion.V3_5, device="cuda", n_estimators=1, random_state=0)
  from tabfm import TabFMClassifier, TabFMRegressor, tabfm_v1_0_0_pytorch
  task = "classification" if binary else "regression"
  if name == "tabfm11":
    import json
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    repo = "google/tabfm-1.1.0-pytorch"
    revision = "d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a"
    config = Path(hf_hub_download(repo, f"{task}/config.json", revision=revision))
    weights = tabfm_v1_0_0_pytorch.TabFM_HF(**json.loads(config.read_text()))
    checkpoint = hf_hub_download(repo, f"{task}/model.safetensors", revision=revision)
    weights.load_state_dict(load_file(checkpoint), strict=True)
    weights.eval().to(torch.bfloat16)
  else:
    weights = tabfm_v1_0_0_pytorch.load(model_type=task)
  weights.to("cuda")
  cls = TabFMClassifier if binary else TabFMRegressor
  return cls(model=weights, n_estimators=1, random_state=0)


def predict_fold(model, xy, X, y, ref, query, query_x=None):
  features = np.column_stack((xy[ref], X[ref]))
  queries = np.column_stack((xy[query], X[query] if query_x is None else query_x))
  model.fit(features, y[ref].astype(int if model.binary else np.float32))
  if model.binary:
    pos, = np.flatnonzero(model.classes_ == 1)
    return model.predict_proba(queries)[:, pos]
  return model.predict(queries)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True, choices=("tabfm10", "tabfm11", "tabpfn35"))
  ap.add_argument("--task", required=True, choices=("binary", "continuous"))
  ap.add_argument("--out", required=True, type=Path)
  ap.add_argument("cases", nargs="+", type=Path)
  args = ap.parse_args()
  binary = args.task == "binary"
  model = estimator(args.model, binary)
  model.binary = binary
  for case in args.cases:
    evaluate(model, case, args.out / args.model, predict_fold=predict_fold)
