# Spatial fine-tuning of Google TabFM on GPU host

## Outcome

GPU host finished all eight cases at 14:42:57 UTC. The GPU run took **7 minutes 48 seconds**, including startup, validation, controls, and scoring. All eight GPUs were released. The tmux session closed normally. Its logs and checkpoints are available in this directory.

**Keep the full-context frozen TabFM as the comparison default.** It had lower pooled error than the adapted model on all eight cases. The trained scales beat the matched frozen neighborhood control on six cases. Every gain was smaller than 0.015%. Against the ArcPy GWR reference, the adapted model won three of six real cases and lost both synthetic cases. It won 18 of 40 individual folds against GWR and 22 of 40 against the matched control.

| Seed-zero case | ArcPy GWR | Frozen full context | Frozen 64-row context | Trained 64-row context |
| --- | ---: | ---: | ---: | ---: |
| clearwater binary | 0.593479 | 0.599810 | 0.626721 | 0.626657 |
| election binary | 1.790989 | 0.223249 | 0.330338 | 0.330293 |
| places continuous | 2.209729 | 1.983660 | 2.296453 | 2.296110 |
| pm25 continuous | 13.908647 | 6.147537 | 7.199751 | 7.199104 |
| sdoh continuous | 5.117127 | 4.176633 | 4.939988 | 4.940556 |
| seattle continuous | 0.074840 | 0.069424 | 0.077344 | 0.077340 |
| synthetic binary | 0.371249 | 0.386530 | 0.449563 | 0.449537 |
| synthetic continuous | 0.784014 | 0.554412 | 1.041685 | 1.041899 |

Binary rows report log loss. Continuous rows report MAE in the target units. Lower values are better. On Clearwater, GWR retained the advantage even in the farthest third of test locations, where its log loss was 0.5703 and the adapted model scored 0.6334. The experiment changed both preprocessing and context relative to the full estimator. The paired 64-row columns isolate the effect of retraining. The run used one spatial split and 28,787 held-out predictions per method. It gives no estimate of split-to-split uncertainty. [Fold scores](scores.csv) · [Probability calibration](calibration.csv) · [Error by distance](distance.csv) · [Held-out predictions and context indices](evaluation/)

## Where errors cluster

ArcGIS Pro 3.8.1 measured lower positive residual Moran’s I for the adapted model than for GWR on all six real maps. Most of the difference was already present in the frozen neighborhood control. Nearby predictions still made similar errors on every map. Smaller clusters of similar errors and smaller prediction error are separate outcomes. [ArcPy indices, z-scores, and p-values](moran/)

| Case | GWR | Frozen 64-row context | Trained 64-row context |
| --- | ---: | ---: | ---: |
| clearwater binary | 0.149572 | 0.084095 | 0.083960 |
| election binary | 0.260317 | 0.143470 | 0.143468 |
| places continuous | 0.408804 | 0.373036 | 0.372891 |
| pm25 continuous | 0.786910 | 0.511669 | 0.511188 |
| sdoh continuous | 0.142737 | 0.114309 | 0.114241 |
| seattle continuous | 0.427538 | 0.313109 | 0.312535 |

## Run and recovery

On 4 December 2026 at 14:35:09 UTC, the detached tmux session `geofm-scales` started in the project directory on GPU host. Window 0 runs the training and evaluation supervisor. Window 1 watches validation loss. The session exits after the jobs finish. The logs remain on the host.


To inspect progress without attaching, run these commands from the GPU host project root.

```sh
tail -n 2 scale-run/logs/*.log
cat scale-run/logs/early-stop.log
ls scale-run/checkpoints/*/*.pt
nvidia-smi
```

| GPU | First assignment | Learning rate |
| --- | --- | --- |
| 0, 1, 2 | TabFM 1.0 binary classification | 0.0001, 0.0003, 0.001 |
| 3, 4, 5 | TabFM 1.1 regression | 0.0001, 0.0003, 0.001 |
| 6 | Frozen binary context control | — |
| 7 | Frozen regression context control | — |

After early stopping, seven released GPUs began scoring the selected checkpoints while GPU 7 finished the regression control. The live run used a temporary third tmux window named `scoring` for this overlap. The reproducible supervisor now schedules that overlap directly. A per-case file lock prevents duplicate evaluation of the same case and checkpoint within this run directory. It selects one checkpoint per task using synthetic validation loss. Hardware consisted of eight RTX PRO 6000 Blackwell GPUs. The run used the existing `nc-env` environment and offline cached weights. The weights are for non-commercial research. [Release hashes and package details](../noncommercial-s0/README.md)

## Training procedure

Each synthetic map has 192 locations. The generator places 144 on the reference side of a spatial split. An update uses four queries sampled from the remaining 48 locations. The generator cycles through four processes, including a weak-spatial-signal control. Each query sees 48 training locations sampled without replacement with exponential distance weights plus 16 sampled uniformly from the remainder. The distance to the 32nd reference neighbor sets the range. Coordinates use meters. Each query's context determines its feature means and standard deviations. Features are clipped to ±10 after standardization.

Each worker starts from frozen bfloat16 weights. A float32 vector multiplies the input to the final feed-forward output projection. AdamW updates only the scales, with zero weight decay and a gradient norm limit of 1. The classifier minimizes cross-entropy for the first two logits. The regressor minimizes absolute error on context-standardized targets. The unit-scale check requires exact equality with the unmodified raw forward path. A first-step check verifies that the scale gradient is nonzero, the scales change, and the backbone has no gradients. The estimator's full preprocessing is used in the earlier full-context benchmark. The new frozen control uses the same raw forward path and preprocessing as the trained model. Only that paired control isolates the effect of the scales.

## Model selection and stopping

Validation uses 32 fixed synthetic maps with seeds 100000–100031. Training uses seeds 1–4000. Workers validate after the first update and every 100 updates. The watcher polls completed validation records every five seconds. An improvement greater than 0.1% relative to the last qualifying validation loss resets patience. Five successive checks without that improvement stop that worker. Even smaller improvements can win the best checkpoint. The stopping rule uses the logged six-decimal values. Selection uses full precision.

Each worker atomically writes `best.pt` with its scales, task, learning rate, update and validation loss. It also writes `latest.pt` with optimizer state for restart. Running the same training command against that directory resumes at the next update. An SSH disconnect requires only a tmux reattachment. Host loss or expiry of the ephemeral NVMe disk requires a separate backup. The supervisor caps training at 4,000 updates or hour 16 from start. The enclosing timeout caps the GPU run at 24 hours. ArcPy diagnostics run separately on Windows.

## Reproduce the launch

From a fresh GPU host project directory with the saved cases, staged code, cached weights and `nc-env`, run the commands below. Use a fresh output directory for an independent experiment. The scripts use `scale-run/` relative to the project root.

```sh
mkdir -p scale-run/logs
tmux new-session -d -s geofm-scales -c "$PWD" 'set -o pipefail; timeout 24h bash scripts/gpu_tabfm_scales.sh 2>&1 | tee -a scale-run/logs/session.log'
tmux new-window -d -t geofm-scales -n validation -c "$PWD" 'python3 -u scripts/watch_tabfm_scales.py 2>&1 | tee -a scale-run/logs/early-stop.log'
```

Use the five original seed-zero spatial folds. Score the observed binary outcomes with log loss and continuous outcomes with mean absolute error. Record the input SHA-256, per-fold predictions and residuals. Store neighborhood indices in case-file row order. Use identical indices for the scale adapter and its frozen control. The ArcGIS reference consists of the saved ArcPy GWR predictions. [Training code](../../geofm/train_tabfm_scales.py) · [Supervisor](../../scripts/gpu_tabfm_scales.sh) · [Loss watcher](../../scripts/watch_tabfm_scales.py) · [Literature and rationale](../../docs/literature.md)

## Validation loss and checkpoint selection

All six workers stopped at update 500 after five checks below the required improvement. The last stop occurred at 14:36:16 UTC, 67 seconds after launch. Each worker used 47–51 seconds for its training loop through the last completed check. The smallest validation loss selected learning rate 0.001 for both tasks.

| Task | Trainable scales | First measured loss | Best validation loss | Selected update | Peak allocated GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary | 8,192 | 0.719243 | 0.719089 | 100 | 3,242 MiB |
| Continuous | 4,096 | 0.511706 | 0.511467 | 500 | 876 MiB |

<img src="validation-loss.png" width="680" alt="Synthetic validation loss at six checkpoints for each of three learning rates. All curves stay within a narrow range through update 500.">

The plots use separate vertical scales. Differences are small. The regression curve at 0.001 was still trending down at the last check. Its cumulative gain fell below the preset 0.1% threshold. This result establishes a practical stopping point under that rule. [Worker logs](logs/) · Saved checkpoints (not in this repository: they derive from TabFM weights, which have a non-commercial license)

## Reproduce the comparison

Run the following command from the repository root after copying the GPU outputs into this result directory.

```sh
PYTHONPATH=. .venv/bin/python results/tabfm-scales-s0/summarize.py
```

The summary checks the case digest and joins every prediction by row and fold. It checks that the adapter and control received the same 64 distinct reference positions and that each reference came from a different fold than the query. It scores both models, the full-context estimator, and GWR against the observed targets. The distance breakdown uses the nearest training point in projected kilometers and groups queries by within-case distance tertile. Ties can produce unequal group sizes. The binary calibration table reports the observed event frequency for each occupied probability bin of width 0.1.

Run the residual check with the licensed ArcGIS Pro Python interpreter. The script uses a temporary geodatabase on local Windows storage and the same eight-nearest-neighbor weights for all three residual vectors. It saves one JSON file per real dataset. Process completed input pairs again after a partial transfer by rerunning the command.

```text
python results/tabfm-scales-s0/arcgis_residuals.py
```
