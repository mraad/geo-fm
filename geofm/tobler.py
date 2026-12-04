"""Spatial TabICLv2 pilot. Run with tabicl==2.2.1 (the attention interface is version-specific)."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def episode(seed, binary, process, ordinary=None):
  """Put a randomly oriented contiguous held-out strip last; coordinates are meters."""
  rng = np.random.default_rng(seed)
  n = 192
  xy = rng.uniform(-1, 1, (n, 2))
  axis = xy @ rng.normal(size=2)
  X = rng.normal(size=(n, rng.integers(3, 12)))
  signal = X @ rng.normal(size=X.shape[1]) / np.sqrt(X.shape[1])
  phase = xy @ rng.normal(size=2) * rng.uniform(1, 8) + rng.uniform(0, 6)
  if ordinary is not None:
    features, labels, widths, _, _ = ordinary.get_batch()
    X, y = features[0, :, :int(widths[0])].numpy(), labels[0].numpy()
  else:
    if process == 0:
      signal += 2 * np.cos(phase)
    elif process == 1:
      signal += 2 * np.sin(phase) * X[:, 0]
    elif process == 2:
      signal += np.where(phase > np.median(phase), 2, -2)
    y = rng.binomial(1, 1 / (1 + np.exp(-signal))) if binary else signal + rng.normal(0, .3, n)
  order = np.argsort(axis)
  return (xy * 10 ** rng.uniform(3, 6))[order], X[order], y[order], 144


class SpatialTabICL(nn.Module):
  def __init__(self, binary, spatial, device, ranges_only=False):
    super().__init__()
    from tabicl import TabICLClassifier, TabICLRegressor
    estimator = TabICLClassifier() if binary else TabICLRegressor()
    estimator._load_model()
    self.base = estimator.model_
    self.version = estimator.checkpoint_version
    self.binary = binary
    self.base.requires_grad_(False)
    block = self.base.icl_predictor.tf_icl.blocks[-1]
    block.requires_grad_(not ranges_only)
    self.log_ranges = nn.Parameter(torch.linspace(math.log(1000), math.log(1e6), block.attn.num_heads - 1)) if spatial else None
    self.to(device)
    # TabICL's training path preserves sample order and accepts a differentiable mask.
    self.train()
    if self.base.dropout or self.base.icl_predictor.tf_icl.recompute:
      raise ValueError("This adapter requires deterministic, non-recomputed attention")

  def forward(self, xy, X, labels):
    device = next(self.parameters()).device
    xy, X, labels = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in (xy, X, labels)]
    n = len(labels)
    if xy.ndim != 2 or xy.shape[1] != 2 or X.ndim != 2 or len(xy) != len(X):
      raise ValueError("Expected matching feature rows and planar (x, y) coordinates in meters")
    if labels.ndim != 1 or not 1 < n < len(X):
      raise ValueError("Supply at least two reference labels followed by one or more query rows")
    features = torch.cat((xy, X), dim=1)
    features = ((features - features[:n].mean(0)) / features[:n].std(0, unbiased=False).clamp_min(1e-6)).clamp(-10, 10)
    center = labels.mean() if not self.binary else 0
    scale = labels.std(unbiased=False).clamp_min(1e-6) if not self.binary else 1
    hook = None
    if self.log_ranges is not None:
      distances = torch.cdist(xy - xy[:1], xy[:n] - xy[:1], compute_mode="donot_use_mm_for_euclid_dist")
      rates = torch.cat((self.log_ranges.neg().exp(), self.log_ranges.new_zeros(1)))
      bias = -distances[None, None] * rates[None, :, None, None]
      def add_bias(module, args, kwargs):
        return args, dict(kwargs, attn_mask=bias)
      hook = self.base.icl_predictor.tf_icl.blocks[-1].register_forward_pre_hook(add_bias, with_kwargs=True)
    try:
      out = self.base(features[None], ((labels - center) / scale)[None])[0]
    finally:
      if hook is not None:
        hook.remove()
    return out[:, :2] if self.binary else out * scale + center

  def loss(self, sample):
    xy, X, y, n = sample
    out = self(xy, X, y[:n])
    truth = torch.as_tensor(y[n:], device=out.device)
    if self.binary:
      return F.cross_entropy(out, truth.long())
    err = truth.float()[:, None] - out
    q = torch.arange(1, out.shape[1] + 1, device=out.device) / (out.shape[1] + 1)
    return torch.maximum(q * err, (q - 1) * err).mean()

  def restore(self, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    expected = {k for k, p in self.named_parameters() if p.requires_grad}
    if ck["base"] != self.version or set(ck["weights"]) != expected:
      raise ValueError("Checkpoint does not match the base model and spatial adapter")
    self.load_state_dict(ck["weights"], strict=False)


def train(args):
  import random
  if args.steps < 1:
    raise ValueError("Training requires at least one update")
  random.seed(0)
  np.random.seed(0)
  torch.manual_seed(0)
  binary = args.task == "binary"
  model = SpatialTabICL(binary, args.variant != "prior", args.device, ranges_only=args.variant == "ranges")
  ordinary = None
  if args.variant == "distance":
    from tabicl.prior._dataset import PriorDataset
    ordinary = PriorDataset(regression=not binary, batch_size=1, batch_size_per_gp=1, max_classes=2,
                            min_features=3, max_features=10, max_seq_len=192, n_jobs=1)
  opt = torch.optim.AdamW([dict(params=model.base.icl_predictor.tf_icl.blocks[-1].parameters(), lr=1e-5)] +
                          ([dict(params=[model.log_ranges], lr=.01, weight_decay=0)] if model.log_ranges is not None else []))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  best = float("inf")
  for step in range(1, args.steps + 1):
    opt.zero_grad()
    loss = model.loss(episode(step, binary, (step - 1) % 4, ordinary))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()
    if step % 16 == 0 or step == args.steps:
      with torch.no_grad():
        val = np.mean([model.loss(episode(100000 + i, binary, i % 4)).item() for i in range(8)])
      print(f"step={step} validation={val:.6f}", flush=True)
      if val < best:
        best = val
        weights = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
        tmp = args.out.with_suffix(".tmp")
        torch.save(dict(weights=weights, base=model.version, step=step, validation=float(val)), tmp)
        tmp.replace(args.out)
  model.restore(args.out)
  with torch.no_grad():
    assert torch.isfinite(model.loss(episode(123456, binary, 3)))


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", choices=("binary", "continuous"), required=True)
  ap.add_argument("--variant", choices=("prior", "distance", "both", "ranges"), required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--steps", type=int, default=128)
  ap.add_argument("--device", default="cuda")
  train(ap.parse_args())
