# AblatedModel revision report - two-component strain ablation pipeline

Date: 2026-12-30. Scope: revise `src/beam_pinn/pinn/model_ablated.py`, `notebooks/train_ablated_model.ipynb`
and `tests/test_ablated_model.py` per the controlled-ablation spec. Targeted changes only;
the replica module, its trainer, the dataset, the stored noise channels, sensor positions,
geometry and all baseline checkpoints are untouched.

## 1. Primary ablation configuration

- Notebook: `INPUT_COMPONENTS = ('exx', 'eyy')` is now the **primary** experiment and is
  labelled as such in the config cell and in the opening markdown. The three-component
  baseline `('exx', 'eyy', 'exy')` and the longitudinal-only `('exx',)` remain selectable
  and are documented as retained configurations.
- Module: `AblatedModel.__init__` default is now `('exx', 'eyy')` (was `('exx',)`), so a
  default-constructed model is the primary ablation; docstring states the primary config
  and that the shear-strain SENSOR INPUT is the only ablated quantity while the internal
  constitutive/equilibrium calculations keep predicting sigma_xy and the full strain tensor.
- Component selection is applied consistently (verified by tests): input dimensionality
  (in_features 5 / 8 / 11 and n_feat 3 / 6 / 9 for the three configs), sensor normalization
  buffers, forward-pass feature construction, the sensor/data consistency loss, evaluation
  and noise generation (selected columns only), and checkpoint serialization (config
  round-trip).
- Outputs remain the five fields ux, uy, sigma_xx, sigma_yy, sigma_xy: `forward` and the
  eq/const losses are unchanged from the parent; only the sensor-input selection changed.

## 2. Component-wise noise generation (independent measurement noise)

`evaluate_component_noise` rewritten:

- sigma[j, k] = (pct/100) * std of sensor j / component k over the CLEAN TRAINING cases
  only (eval data never enters the scale estimate - tested).
- Every realization draws an independent N(0, sigma^2) value for EVERY held-out case,
  sensor and selected component: noise array shape (n_cases, num_sensors, n_per); no shared
  realizations across cases, no persistent sensor bias, no global-RMS definition.
- At least five realizations (notebook uses 5); results carry `n_realizations`, `seed`,
  `pct`, per-realization pooled errors, and pooled mean/std; the notebook prints the
  realization count and seed alongside the pooled numbers.
- The stored global-RMS channels (`noise_0pct`, `noise_3pct`) are evaluated separately and
  unchanged, so comparison against the original replica remains possible.

## 3. Controlled comparison

Unchanged from the replica: train/val split (20/4, val = 30/50/70/90 N), dataset
(`cantilever_tipload_both.h5`), collocation count and locations (2,334, shared across
cases, same seed), network depth/width (6 x 30), the five loss categories, per-point
SA-PINN lambda optimization, Adam-then-L-BFGS sequence, residual scaling (minmax default),
boundary conditions and loading, field-output normalization, clean-training/noisy-eval
protocol. `sensor_scaling='std'` remains available but is a separate experiment; the
primary run keeps min-max. Parameter counts per input configuration are printed and
recorded in every ledger row (`n_theta_params`): 4,991 (exx-only) / 5,081 (exx+eyy) /
5,171 (three-component) at width 30, depth 6.

## 4. Checkpoint and resume integrity

- The constructor now records provenance in `config`: dataset_name, train_names,
  val_names, seed, adam_lr, lambda_lr, adam_target, lbfgs_max_iter, plus the pre-existing
  input_components, sensor_scaling, num_sensors, hidden_layers, width, residual_scaling.
  Save/load round-trips all of them (tested).
- New `assert_checkpoint_compatible(path, **intended)` raises a ValueError listing every
  disagreeing field (missing provenance counts as a mismatch when intended supplies it).
  The notebook calls it before resuming (training cell) and before recovery evaluation
  (recovery cell), so an xx-only checkpoint can never silently resume or evaluate as an
  xx+yy model (tested).
- Checkpoint/resume/ledger paths are tagged by configuration:
  `CKPT_TAG = 'ablated_<dataset>_<components>_<scaling>'`, e.g.
  `ablated_both_exx+eyy_minmax.pt`, `..._resume.pt`, `..._results.jsonl` - distinct paths
  per configuration.
- Baseline checkpoints untouched: `runs/paper_replica_model/` and the local diagnostic
  scratch checkpoint were not written during this revision; workstation checkpoints are
  unaffected by local runs.

## 5. L-BFGS convergence audit

The parent replica's audited `lbfgs_convergence_status` is reused unchanged through
`train_paper_replica`; no independent or simplified criterion was introduced. Every run
reports: Adam gate reached (`gate`, `adam_converged`), L-BFGS converged flag, termination
status (loss_increased / converged_stationary / stalled_or_line_search_failed /
budget_exhausted / stopped_early), initial and final loss, relative loss change, gradient
infinity and L2 norms, closure-evaluation count, max_iter, `budget_exhausted`, and the
torch tolerances (1e-7 / 1e-9). A budget-limited run is reported as `budget_exhausted`,
never as converged; a small loss reduction alone cannot establish convergence. Documented
limitation: `torch.optim.LBFGS` does not expose its optimizer-iteration count, so
closure evaluations (>= optimizer iterations) plus max_iter and the budget flag are the
reported proxy; this is stated in the status dict's documentation and the notebook notes.

## 6. Test results

`PYTHONPATH=src ./venv/bin/python -m pytest tests/ -q` -> **41 passed** (25 replica +
16 ablated), 2.4 s. `./venv/bin/python models/model_ablated.py` -> ABLATED MODEL SELFTEST OK.

Coverage map (spec item -> test):
1. dims for three configs -> test_input_dimensions (+ three-config extension)
2. normalization selection -> test_normalization_modes
3. forward selection -> test_exy_is_ignored, test_two_component_uses_eyy
4. data-loss selection -> test_data_loss_ignores_exy
5. independent noise across cases -> test_noise_independent_per_case
6. sigma from clean training only -> test_noise_sigma_ignores_eval_data
7. reproducibility / distinct realizations -> test_noise_reproducible_and_distinct
8. checkpoint integrity -> test_save_load_roundtrip, test_provenance_roundtrip
9. incompatible resume rejection -> test_incompatible_resume_rejected
10. L-BFGS status propagation -> test_lbfgs_report_fields

One test bug found and fixed during verification: the reproducibility test's monkeypatched
`evaluate_replica` returned `torch.rand()` values, making same-seed reproduction impossible
by construction; the recorder is now deterministic in the captured probes.

## 7. Deliverables and reproduction

- `src/beam_pinn/pinn/model_ablated.py` (revised), `notebooks/train_ablated_model.ipynb` (revised),
  this report, test results above.
- Tests: `PYTHONPATH=src ./venv/bin/python -m pytest tests/ -q`
- Self-test: `./venv/bin/python src/beam_pinn/pinn/model_ablated.py`
- Workstation training run (NOT launched by this revision): set
  `BEAM_SCRATCH=runs\ablated_model`, open the notebook, run cells; the primary two-component
  configuration is the default.

## 8. Scientific-constraint compliance

No noise augmentation; the five loss categories, stored noise channels, sensor positions,
geometry and FEA dataset are unchanged; no shared-sensor-bias experiment; architecture
unchanged beyond the input-dimension adjustment; no robustness claim is made - the
undertrained smoke runs (clean 1.0708 vs stored-3% 1.0576 vs independent component-noise
1.0707 pooled disp) demonstrate only noise-invariance of the input pathway at smoke scale,
not accuracy. The production run and the robustness verdict against the stored channel and
the independent component-wise experiment remain for the user to launch and evaluate.

## 9. Postscript - first production evaluation (2026-12-30/31, workstation)

The primary two-component run completed (gate ok at 34,603 Adam iterations; L-BFGS
stopped_early, audited converged=False). Held-out: clean 0.0218/0.0699; stored 3%-noise
channel 0.0466/0.1473 (replica: 5.5583/28.0291); independent component-wise 3% noise
(5 seeds) 0.0245 +/- 0.0025 / 0.0769 +/- 0.0019. The robustness question is therefore
answered with numbers: the ablation removes the distribution-shift blow-up and degrades
gracefully under both noise models; clean accuracy stays within case scatter of the replica
on stress (0.0699 vs 0.0737) and slightly worse on disp (0.0218 vs 0.0156). Full record in
FUTURE_SCOPE.md section 8.

## Process note

Module and test revisions were routed through Codex CLI per the project convention. One
Codex run misplaced the module mid-edit; it was restored and now lives with the other model
definitions in `src/beam_pinn/pinn/model_ablated.py` (final placement per the user's
instruction; the tests and notebook reference that path, and the module resolves the
replica module from its own directory). The notebook transform was applied by a scripted
JSON edit after repeated Codex failures on that file. All verification (pytest, self-test,
smoke, headless notebook cells) was run in the project venv by the parent agent, never
trusted from Codex self-reports.
