"""Headless local runner for the paper-replica notebook (M2 overnight runs).

The notebook's config cell is the single source of truth for configuration: this script
execs it, then runs load -> train (checkpointed, resumable) -> clean eval -> results row,
exactly as the notebook cells would. Launch under caffeinate so the laptop stays awake:

    caffeinate -dimsu ./venv/bin/python scripts/run_replica_local.py

Overrides for probes/smoke (merged over the notebook config, JSON):

    REPLICA_OVERRIDE='{"MAX_ADAM_ITERS": 30, "N_COLLOCATION": 250}' \
        ./venv/bin/python scripts/run_replica_local.py

Checkpoints and the results row go to BEAM_SCRATCH (default: local scratch dir), so
progress survives sleeps, reboots and accidental kills: relaunching resumes the Adam
phase from the last CHECKPOINT_EVERY marker.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _config_namespace():
    nb = json.loads((REPO / 'notebooks' / 'train_paper_replica.ipynb').read_text())
    cfg_src = None
    for cell in nb['cells']:
        src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if src.startswith('import importlib.util'):
            cfg_src = src
            break
    if cfg_src is None:
        raise RuntimeError('config cell not found in train_paper_replica.ipynb')
    ns = {'__name__': 'replica_local_config'}
    exec(cfg_src, ns)
    override = json.loads(os.environ.get('REPLICA_OVERRIDE', '{}'))
    ns.update(override)
    return ns


def main():
    ns = _config_namespace()
    pr, DATASET, DATASETS = ns['pr'], ns['DATASET'], ns['DATASETS']
    SEED, N_COLLOCATION = ns['SEED'], ns['N_COLLOCATION']
    TRAIN_NAMES, VAL_NAMES = ns['TRAIN_NAMES'], ns['VAL_NAMES']
    TRAIN_NOISE, EVAL_NOISE, QUADRATURE = ns['TRAIN_NOISE'], ns['EVAL_NOISE'], ns['QUADRATURE']
    DEVICE = ns['DEVICE']

    probe = pr.load_cases(DATASETS[DATASET], TRAIN_NAMES[:1])
    collocation = pr.sample_collocation(probe[0]['L'], probe[0]['H'], N_COLLOCATION, SEED)
    train_cases = pr.load_cases(DATASETS[DATASET], TRAIN_NAMES, collocation=collocation,
                                train_noise=TRAIN_NOISE)
    val_cases = pr.load_cases(DATASETS[DATASET], VAL_NAMES, collocation=collocation,
                              train_noise=TRAIN_NOISE)
    print(f'[local] dataset={DATASET} train={len(train_cases)} val={len(val_cases)} '
          f'collocation={collocation.shape} device={DEVICE}', flush=True)

    ckpt = ns['SCRATCH'] / f'paper_replica_{DATASET}.pt'
    eval_only = bool(os.environ.get('REPLICA_EVAL_ONLY'))
    if eval_only:
        if not ckpt.exists():
            raise SystemExit(f'[local] REPLICA_EVAL_ONLY set but no checkpoint at {ckpt}')
        model = pr.PaperReplicaModel.load(ckpt, map_location=DEVICE)
        status = None
        seconds = 0.0
        print('[local] eval-only mode: loaded checkpoint', ckpt, flush=True)
    else:
        model = pr.PaperReplicaModel(num_sensors=3, hidden_layers=6, width=30,
                                     E=train_cases[0]['E'], nu=train_cases[0]['nu'],
                                     L=train_cases[0]['L'], H=train_cases[0]['H'],
                                     t=train_cases[0]['t'],
                                     residual_scaling=ns['RESIDUAL_SCALING'])
        model.fit_normalization(np.stack([c['sensor_strain'] for c in train_cases]),
                                np.stack([c['field_targets'] for c in train_cases]))
        model.prepare(train_cases, seed=SEED)
        model = model.to(DEVICE)

        t0 = time.time()
        resume_file = ns['SCRATCH'] / f'paper_replica_{DATASET}_resume.pt'
        status = pr.train_paper_replica(
            model, train_cases, device=DEVICE, epochs=ns['MAX_ADAM_ITERS'],
            adam_target=ns['ADAM_TARGET'], adam_lr=ns['ADAM_LR'], lambda_lr=ns['LAMBDA_LR'],
            lbfgs_max_iter=ns['LBFGS_MAX_ITER'], log_every=ns['LOG_EVERY'], seed=SEED,
            lbfgs_rel_tol=ns['LBFGS_REL_TOL'],
            checkpoint_every=ns['CHECKPOINT_EVERY'] or 0,
            resume_path=str(resume_file) if ns['RESUME'] else None)
        seconds = time.time() - t0
        print(f'[local] training done in {seconds:.1f} s; adam_iters={status["adam_iters"]} '
              f'gate={status["gate"]}', flush=True)
        if status['gate'] != 'ok':
            print('*** FAILED CONVERGENCE GATE: Adam cap reached without meeting the '
                  f'unweighted target {ns["ADAM_TARGET"]}; results are NOT a paper-gate '
                  'convergence. ***', flush=True)

        if status.get('lbfgs_nonfinite'):
            print('*** L-BFGS aborted on a non-finite loss (stop_reason=loss_nonfinite); '
                  'checkpoint NOT saved. ***', flush=True)
        else:
            model.save(ckpt)
            print('[local] checkpoint saved:', ckpt, flush=True)

    results = {}
    for ch in EVAL_NOISE:
        r = pr.evaluate_replica(model, val_cases, noise_channel=ch, quadrature=QUADRATURE)
        results[ch] = r
        print(f'[local] --- eval with {ch} sensor input ---', flush=True)
        print(f"[local] pooled rel-L2: disp {r['pooled']['disp']:.4f}  "
              f"stress {r['pooled']['stress']:.4f}", flush=True)
        for name, d, s in r['per_case']:
            print(f'[local]   {name}: disp {d:.4f} stress {s:.4f}', flush=True)
        for name, fp, ft, rel in r['load_recovery']:
            print(f'[local]   load recovery {name}: predicted {fp:.2f} N vs true {ft:.2f} N '
                  f'-> rel err {rel * 100:.3f}%', flush=True)

    row = {'name': f'paper_replica_{DATASET}_local',
           'mode': 'eval_only' if eval_only else 'train',
           'cfg': {'dataset': DATASET, 'n_collocation': N_COLLOCATION,
                   'residual_scaling': ns['RESIDUAL_SCALING'], 'adam_target': ns['ADAM_TARGET'],
                   'adam_lr': ns['ADAM_LR'], 'lambda_lr': ns['LAMBDA_LR'],
                   'lbfgs_max_iter': ns['LBFGS_MAX_ITER'], 'seed': SEED, 'device': DEVICE,
                   'width': 30, 'hidden_layers': 6, 'train_noise': TRAIN_NOISE,
                   'quadrature': QUADRATURE, 'noisy_eval': ns['NOISY_EVAL'],
                   'runner': 'scripts/run_replica_local.py'},
           'seconds': round(seconds, 1),
           'status': ({k: v for k, v in status.items() if k != 'history'} if status
                      else {'gate': 'eval_only_from_checkpoint'}),
           'lambda_report': {k: list(v) for k, v in model.lambda_report().items()},
           'results': {ch: {'pooled': r['pooled'], 'per_case': r['per_case'],
                            'load_recovery': r['load_recovery']}
                       for ch, r in results.items()}}
    out = ns['SCRATCH'] / 'paper_replica_results.jsonl'
    with open(out, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print('[local] row appended to', out, flush=True)


if __name__ == '__main__':
    main()