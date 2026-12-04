"""Early-stop this GPU host run's GNU timeout workers at a validation plateau."""
import os
from pathlib import Path
import re
import signal
import time


def plateau(history):
  anchor = float("inf")
  stalled = 0
  for _, val in history:
    if val < anchor * 0.999:
      anchor, stalled = val, 0
    else:
      stalled += 1
  return stalled >= 5


def workers(root):
  for path in Path("/proc").glob("[0-9]*/cmdline"):
    try:
      args = path.read_bytes().decode().split("\0")
      if (args[0] != "timeout" or "geofm.train_tabfm_scales" not in args
          or "--lr" not in args or (path.parent / "cwd").resolve() != root):
        continue
      dest = Path(args[args.index("--out") + 1])
      if dest.parent == Path("scale-run/checkpoints"):
        yield int(path.parent.name), dest.name
    except (OSError, UnicodeError):
      continue


if __name__ == "__main__":
  assert not plateau([(0, 1.)] * 5)
  assert plateau([(0, 1.)] * 6)
  assert not plateau(list(enumerate([1., 1., 1., 1., 1., .998])))
  root = Path.cwd()
  logs = root / "scale-run/logs"
  seen = False
  while True:
    active = list(workers(root))
    if not active and (seen or len(list((root / "scale-run/checkpoints").glob("*/latest.pt"))) == 6):
      break
    seen = seen or bool(active)
    for pid, name in active:
      lines = (logs / (name + ".log")).read_text()
      history = [(int(step), float(val)) for step, val in
                 re.findall(r"^step=(\d+) validation=([0-9.eE+-]+)", lines, re.M)]
      if history and plateau(history):
        # GNU timeout handles ALRM by terminating its child and returning 124.
        print(f"{time.strftime('%FT%TZ', time.gmtime())} plateau {name} step={history[-1][0]} best={min(v for _, v in history):.6f}", flush=True)
        try:
          os.kill(pid, signal.SIGALRM)
        except ProcessLookupError:
          pass
    time.sleep(5)
