"""pdfm_lite (../pdfm_lite, read-only) location embeddings for every real dataset.

cd ~/GWorkspace/geo-fm && ../pdfm_lite/.venv/bin/python scripts/embed_pdfm_lite.py
Writes data/cache/real/pdfm_lite_<name>.npz (xy, emb[n, 16]); geofm.data.location_embedding() reads it.

pdfm_lite builds its graph from H3 cells in DuckDB; these datasets are points, so this script builds the
same two edge sets directly: proximity = 8 nearest locations (km), relationship = 10 nearest neighbors in
standardized covariates; merged and symmetrized as pdfm_lite.build_pyg_graph does. Then pdfm_lite.train
(GraphSAGE + Huber reconstruction + alignment loss) and pdfm_lite.extract_embeddings.
Inputs are the covariates X only, never the target. All rows are embedded together (unsupervised,
transductive, like kriging the covariates); no fold sees another fold's target.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "pdfm_lite")]
import pdfm_lite  # noqa: E402
from geofm import data  # noqa: E402

EMB, K_PROX, K_REL, CLIP = 16, 8, 10, 4.0


def knn_edges(Z, k):
  idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
  return np.stack([np.repeat(np.arange(len(Z)), k), idx.ravel()])


def embed(xy, X, seed=0):
  torch.manual_seed(seed)
  Xs = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -CLIP, CLIP).astype(np.float32)
  ei = np.concatenate([knn_edges(xy, K_PROX), knn_edges(Xs, K_REL)], axis=1)
  ei = np.concatenate([ei, ei[::-1]], axis=1)
  g = Data(x=torch.from_numpy(Xs), edge_index=torch.from_numpy(np.ascontiguousarray(ei)))
  mods = [pdfm_lite.Modality("covariates", slice(0, X.shape[1]), EMB)]
  model = pdfm_lite.train(g, mods, epochs=60, batch_size=1024, device="cpu")
  return pdfm_lite.extract_embeddings(model, g, np.arange(len(X)), device="cpu")[1]


if __name__ == "__main__":
  for name in data.REAL:
    xy, X, *_ = data.real(name)
    emb = embed(np.asarray(xy, float), np.asarray(X, float))
    assert emb.shape == (len(X), EMB) and np.isfinite(emb).all()
    out = ROOT / "data" / "cache" / "real" / f"pdfm_lite_{name}.npz"
    np.savez_compressed(out, xy=np.asarray(xy, float), emb=emb)
    print(name, emb.shape, out, flush=True)
