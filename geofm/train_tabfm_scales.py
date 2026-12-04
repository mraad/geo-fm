"""Fit and evaluate spatial-context feed-forward scales on frozen Google TabFM."""
import argparse
from contextlib import nullcontext
from functools import partial
import fcntl
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from geofm.bench_noncommercial import estimator
from geofm.bench_tobler import evaluate
from geofm.tobler import episode


def neighbors(xy, ref, query, seed):
  if len(ref) <= 64:
    return ref
  rng = np.random.default_rng(seed)
  d = np.linalg.norm(xy[ref] - xy[query], axis=1)
  bandwidth = max(np.partition(d, 31)[31], 1e-6)
  # Gumbel top-k samples without replacement even when distant weights underflow.
  keys = -d / bandwidth + rng.gumbel(size=len(ref))
  near = np.argpartition(keys, -48)[-48:]
  remaining = np.setdiff1d(np.arange(len(ref)), near)
  return ref[np.sort(np.r_[near, rng.choice(remaining, 16, replace=False)])]


class Scales:
  def __init__(self, binary):
    self.binary = binary
    self.base = estimator("tabfm10" if binary else "tabfm11", binary).model.eval()
    self.base.requires_grad_(False)
    self.layer = self.base.icl_predictor.tf_icl.blocks[-1].linear2
    self.scale = torch.nn.Parameter(torch.ones(self.layer.in_features, device="cuda"))

  def enable(self):
    def apply_scale(module, args):
      return ((args[0].float() * self.scale).to(args[0].dtype),)
    self.layer.register_forward_pre_hook(apply_scale)

  def forward(self, features, labels):
    # Each batch member contains one query after its own labeled context.
    x = torch.as_tensor(features, dtype=torch.float32, device="cuda")
    x = ((x - x[:, :-1].mean(1, keepdim=True)) /
         x[:, :-1].std(1, unbiased=False, keepdim=True).clamp_min(1e-6)).clamp(-10, 10)
    y = torch.as_tensor(labels, dtype=torch.float32, device="cuda")
    center = y.mean(1)
    spread = y.std(1, unbiased=False).clamp_min(1e-6)
    targets = y.long() if self.binary else (y - center[:, None]) / spread[:, None]
    targets = F.pad(targets, (0, 1))
    size = torch.full((len(x),), y.shape[1], device="cuda", dtype=torch.long)
    out = self.base(x, targets, size)[:, -1].float()
    return (out[:, :2] if self.binary else out[:, 0]), center, spread


def sample(seed, binary):
  xy, X, y, n = episode(seed, binary, seed % 4)
  query = np.random.default_rng(seed).choice(np.arange(n, len(y)), 4, replace=False)
  ids = np.stack([neighbors(xy, np.arange(n), q, seed * 192 + int(q)) for q in query])
  return np.column_stack((xy, X))[np.column_stack((ids, query))], y[ids], y[query]


def loss(model, seed):
  x, labels, truth = sample(seed, model.binary)
  out, center, spread = model.forward(x, labels)
  truth = torch.as_tensor(truth, device="cuda")
  if model.binary:
    return F.cross_entropy(out, truth.long())
  return F.l1_loss(out, (truth.float() - center) / spread)


def save(path, state):
  tmp = path.with_suffix(".tmp")
  torch.save(state, tmp)
  tmp.replace(path)


def train(model, args):
  x, y, _ = sample(0, model.binary)
  reference = model.forward(x, y)[0].detach()
  model.enable()
  torch.testing.assert_close(model.forward(x, y)[0], reference, rtol=0, atol=0)
  opt = torch.optim.AdamW([model.scale], lr=args.lr, weight_decay=0)
  args.out.mkdir(parents=True, exist_ok=True)
  latest = args.out / "latest.pt"
  start, best = 0, math.inf
  if latest.exists():
    ck = torch.load(latest, weights_only=True)
    assert ck["task"] == args.task and ck["lr"] == args.lr
    model.scale.data.copy_(ck["scale"])
    opt.load_state_dict(ck["optimizer"])
    start, best = ck["step"], ck["best"]
  timer = time.monotonic()
  print(f"task={args.task} lr={args.lr} scales={model.scale.numel()} identity=exact resume={start}", flush=True)
  for step in range(start + 1, args.steps + 1):
    opt.zero_grad()
    value = loss(model, step)
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_([model.scale], 1., error_if_nonfinite=True)
    if step == 1:
      assert norm.item() > 0 and all(p.grad is None for p in model.base.parameters())
    opt.step()
    if step == 1:
      assert (model.scale != 1).any()
    if step == 1 or step % 100 == 0 or step == args.steps:
      with torch.no_grad():
        val = float(np.mean([loss(model, 100000 + i).item() for i in range(32)]))
      if not math.isfinite(val):
        raise ValueError("Nonfinite validation loss")
      state = dict(task=args.task, lr=args.lr, step=step, scale=model.scale.detach().cpu(), validation=val)
      if val < best:
        save(args.out / "best.pt", state)
        best = val
      save(latest, dict(**state, optimizer=opt.state_dict(), best=best))
      print(f"step={step} validation={val:.6f} best={best:.6f} elapsed_s={time.monotonic()-timer:.1f} peak_MiB={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)


@torch.no_grad()
def predict(model, xy, X, y, ref, query, query_x=None, *, context):
  features = np.column_stack((xy, X))
  predictions = []
  for start in range(0, len(query), 8):
    qs = query[start:start+8]
    ids = np.stack([neighbors(xy, ref, q, int(q)) for q in qs])
    if query_x is None:
      context[qs, :ids.shape[1]] = ids
    rows = features[np.column_stack((ids, qs))]
    if query_x is not None:
      rows[:, -1, 2:] = query_x[start:start+len(qs)]
    out, center, spread = model.forward(rows, y[ids])
    prediction = out.softmax(1)[:, 1] if model.binary else out * spread + center
    predictions.extend(prediction.cpu().numpy())
  return np.array(predictions)


if __name__ == "__main__":
  import pandas as pd
  parser = argparse.ArgumentParser()
  parser.add_argument("task", choices=("binary", "continuous"))
  parser.add_argument("--lr", type=float)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--steps", type=int, default=4000)
  parser.add_argument("--best-of", type=Path, nargs="+")
  parser.add_argument("--cases", type=Path, nargs="+")
  args = parser.parse_args()
  model = Scales(args.task == "binary")
  if args.cases:
    args.out.mkdir(parents=True, exist_ok=True)
    if args.best_of:
      candidates = [torch.load(p, weights_only=True, map_location="cpu") for p in args.best_of]
      assert all(c["task"] == args.task for c in candidates)
      winner = min(range(len(candidates)), key=lambda i: candidates[i]["validation"])
      ck = candidates[winner]
      checkpoint_hash = hashlib.sha256(args.best_of[winner].read_bytes()).hexdigest()
      model.scale.data.copy_(ck["scale"])
      model.enable()
      print("selected", {k:v for k,v in ck.items() if k != "scale"}, flush=True)
    for case in args.cases:
      lock = args.out / (case.stem + ".lock")
      with (lock.open("a+") if args.best_of else nullcontext()) as handle:
        if handle:
          fcntl.flock(handle, fcntl.LOCK_EX)
          stamp = checkpoint_hash + ":" + hashlib.sha256(case.read_bytes()).hexdigest()
          handle.seek(0)
          if handle.read() == stamp and all((args.out / (case.stem + suffix)).exists()
                                            for suffix in (".json", ".csv", "-context.npz")):
            print(case.stem, "already scored with selected checkpoint", flush=True)
            continue
        context = np.full((len(pd.read_csv(case)), 64), -1, dtype=np.int32)
        evaluate(model, case, args.out, predict_fold=partial(predict, context=context))
        assert np.all(context[:, 0] >= 0)
        np.savez_compressed(args.out / (case.stem + "-context.npz"), indices=context)
        if handle:
          handle.seek(0)
          handle.truncate()
          handle.write(stamp)

  else:
    if args.lr is None or args.steps < 1:
      parser.error("training requires --lr and positive --steps")
    train(model, args)
