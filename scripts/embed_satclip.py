"""SatCLIP location embeddings (Microsoft, MIT; ViT16-L40) for the real datasets that have lon/lat.

uv run --python 3.11 --with git+https://github.com/microsoft/satclip.git --with pandas --with pyarrow \
  python scripts/embed_satclip.py
Writes data/cache/real/satclip_<name>.npz (lonlat, emb[n, 256]); geofm.data.location_embedding() reads it.
Not a project dependency: embeddings are computed once and cached.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from satclip.load import get_satclip

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from geofm import data  # noqa: E402

model = get_satclip(hf_hub_download("microsoft/SatCLIP-ViT16-L40", "satclip-vit16-l40.ckpt"), device="cpu")
for name in data.REAL:
  ll = data.real(name, lonlat=True)[5]
  if ll is None:
    continue
  with torch.no_grad():
    emb = model(torch.tensor(ll, dtype=torch.float64)).float().numpy()  # input order: lon, lat
  out = ROOT / "data" / "cache" / "real" / f"satclip_{name}.npz"
  np.savez_compressed(out, lonlat=ll, emb=emb)
  print(name, emb.shape, out)
