# beam-bending-pinn

A physics-informed neural network (PINN) surrogate that reconstructs full-field displacement
and stress of a cantilever beam from sparse strain-rosette readings, following Go, Noh & Lim
(2025), *MSSP* 224:112009. Built as a research-understanding project: FEA dataset pipeline
(CalculiX), custom PyTorch PINN with six loss terms, and a 27-configuration ablation sweep
whose negative results motivate the graph-operator extension planned in `FUTURE_SCOPE.md`.

Read first: `REPORT.md` (what we did, what we found), `FUTURE_SCOPE.md` (research gap and
plan), `PLAN.md` (original phases and acceptance gates).

## Repository layout

```
beam-bending-pinn/
├── REPORT.md                  # full report: method, experiments, findings
├── FUTURE_SCOPE.md            # research directions; §8 experiment record, §9 plan
├── PLAN.md                    # origin plan, phases, acceptance criteria
├── README.md                  # this file
├── requirements.txt
├── literature/full-field-stress.pdf   # the reference paper
├── reports/mesh_convergence.md        # FEA validation vs beam theory
├── data/
│   ├── cantilever_tipload.h5          # 10 cases, 20x2 mesh (coarse baseline)
│   ├── cantilever_tipload_dense.h5    # 10 cases, 100x10
│   ├── cantilever_tipload_many.h5     # 24 cases, 20x2
│   ├── cantilever_tipload_both.h5     # 24 cases, 100x10
│   ├── cantilever_tipload_probe200.h5 # 20 cases, 200x20 (mesh probe)
│   ├── cantilever_tipload_xdense.h5   # 20 cases, 200x20 (frozen baseline; 16/4 split)
│   └── *_runs/                        # per-dataset FEA run artifacts (gitignored)
├── scripts/
│   ├── build_dataset.py       # FEA deck -> ccx -> frd -> HDF5 (idempotent, resumable)
│   ├── mesh_convergence.py    # phase-1 mesh study behind reports/
│   ├── smoke_cantilever.py    # phase-0 smoke solve
│   └── run_experiments.py     # ablation runner: CONFIGS e0-e27, JSONL ledger
├── src/beam_pinn/
│   ├── analytics/             # Euler-Bernoulli / Timoshenko exact solutions
│   ├── dataset/               # HDF5 schema, builder, sensor extraction, noise channels
│   ├── fea/                   # CalculiX deck generation, runner, frd parsing
│   └── pinn/
│       ├── model.py           # base Model: 5 outputs, 6 losses, normalization, SA hooks
│       └── model-sapinn.py    # PerPointSAPinn variant (paper's per-point lambda masks)
├── notebooks/
│   ├── inspect_dataset.ipynb  # read-only dataset inspection
│   ├── train_pinn.ipynb       # interactive training notebook (field-loss wiring, progress)
│   └── run_experiments.ipynb  # Colab driver: clone -> env -> Drive -> run any CONFIG
├── tests/                     # test_dataset.py, test_pinn_model.py (11 tests)
└── models/                    # saved checkpoints (e.g. cantilever_tipload_pinn.pt)
```

## Setup

Python 3.14 virtualenv in-repo (`venv/`); any 3.11+ environment works.

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src          # or run pytest as below
PYTHONPATH=src ./venv/bin/python -m pytest tests/ -q     # expect: 11 passed
```

FEA regeneration additionally needs CalculiX (`brew tap costerwi/homebrew-calculix &&
brew install calculix-ccx` on macOS); datasets are tracked in git, so you only rebuild if you
change geometry/mesh/sensors.

## Datasets

One HDF5 per configuration; group per load case with `meta`, `coords`, `displacement`,
`stress`, `strain`, `sensors/{noise_0pct,noise_1pct,noise_3pct}`, `analytic/`. The xdense
dataset (200x20 mesh, 12,441 nodes/case, 20 cases) is the frozen-baseline split: 16 training
loads, 4 held-out at 30/50/70/90 N. Validation is always by whole load cases.

## Running experiments

Local (CPU/GPU; MPS is intentionally never selected — ~3x slower for this model):

```
source venv/bin/activate && export PYTHONPATH=src
./venv/bin/python scripts/run_experiments.py e22
```

Each run appends one JSON row to `exp_results.jsonl` in `BEAM_SCRATCH` (hard-coded fallback
`/Users/manitvig/.hermes/cache/scratch`; set `BEAM_SCRATCH=/path/to/dir` to override) and
saves `<name>.pt` there. Environment hooks:

- `BEAM_ROOT` — repo root override (notebook-driven runs and Colab rely on this)
- `BEAM_SCRATCH` — results/checkpoints directory
- `RUN_CONFIG_OVERRIDE='{"epochs":25,"save_every":10}'` — JSON merge into the selected config,
  recorded in the results row (used for probes like e24@96 without editing CONFIGS)

Runs are checkpoint-and-resume: with `resume=True` (set for e23-e27) the runner saves
`<name>_ckpt.pt` + epoch sidecar every `save_every` epochs (default 500) and a relaunch
continues from the marker instead of restarting.

### Configurations (headline val disp/stress rel-L2)

e0/e5 SA-PINN vs fixed weights (coarse mesh); e4 Fourier PE (collapse); e6/e7 capacity vs
schedule; e11/e12/e13 mesh vs samples; e18/e19 long schedule; e20 per-point SA-PINN;
e21/e21s xdense budget probes; **e22 frozen baseline 0.0069/0.0543**; e23 noise-augmentation
(rejected); e24 capacity (96 via override; 128 OOMs 16 GB GPUs); e25/e26 SA-PINN at matched
full budget (both rejected); e27 cosine LR (stability only). Full table with verdicts:
`REPORT.md` §4 and `FUTURE_SCOPE.md` §8.

### Colab

Upload or clone the repo, then `notebooks/run_experiments.ipynb`: clone cell, env cell (sets
`BEAM_ROOT`, `BEAM_SCRATCH`, cds into the repo), optional Drive-mount cell (checkpoints then
survive session disconnects), a cell selecting `EXPERIMENT` + optional `OVERRIDE`, the run
cell, and a download cell for `exp_results.jsonl`. Set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the env cell; width-128 full-batch
still OOMs on a 16 GB T4 (true peak ~14.4 GiB), so use `RUN_CONFIG_OVERRIDE='{"width":96}'`
for capacity probes.

### Kaggle

Kaggle kernels have no outbound network by default: either enable the Internet toggle in
notebook settings, or upload the repo (zip or as a dataset input) and point `BEAM_ROOT` at
the unpacked/attached path. Same runner, same configs.

## Adding a new experiment

1. Add an entry to `CONFIGS` in `scripts/run_experiments.py`. Keys: `dataset`,
   `val_magnitudes`, `device`, `pe`, `width`, `trainable`, `epochs`, `lbfgs`, `weights`,
   `variant` (path to a Model subclass file), `noise_augment`, `noise_channels`,
   `eval_noise_channels`, `lr_cosine`, `resume`, `save_every`.
2. For a new architecture, add a Model subclass file next to `model-sapinn.py` and register
   it via `variant=`; the runner loads it by path (module name sanitized) and requires
   `prepare(cases)` to register any trainable parameters before optimizer construction.
3. Run it, then analyze the JSONL row (pooled and per-case metrics, learned weights, seconds).

## Metrics

Relative L2 against FEA truth, pooled over held-out cases: displacement = `(ux, uy)`,
stress = `(sxx, syy, sxy)`; per-case values and per-noise-channel values (`per_channel` in
the JSONL) are recorded for every run. Load recovery (integrating inferred boundary traction)
is the paper's inverse-problem metric; see `REPORT.md` §4 for current numbers.

## Known pitfalls

- MPS: never use for this model (kernel-launch bound; ~3x CPU). `device='auto'` encodes this.
- M2 MacBook thermally throttles under sustained full-core load; long runs belong on GPU.
- Workstation GTX 1650 Super (4 GB) OOMs on the experiment load; 16 GB T4 handles everything
  except width-128 full batch.
- Notebook-driven runs need `BEAM_ROOT` set (path resolution no longer trusts cwd).
- GPU and CPU arithmetic are not bit-identical; keep one device family per comparison table.

## Tests

`PYTHONPATH=src ./venv/bin/python -m pytest tests/ -q` covers the dataset round-trip and the
PINN model: field-loss scaling, normalization, per-case equalization invariance, SA-PINN
λ-registration ordering and init bit-identity, and trainable-weight behavior (11 tests).
