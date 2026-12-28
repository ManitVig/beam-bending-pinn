"""Run comparable training experiments against the beam-bending PINN.

Reuses notebook cells 0-1 (imports + load_case) for data assembly; supports
dataset override (baseline/dense/many/both), device override (cpu/mps), and a
generic held-out split (validation = cases with magnitude 50 N and 90 N, which
reproduces the notebook split exactly on the baseline dataset).
Appends one JSON line per run to exp_results.jsonl.
Usage: ./venv/bin/python run_experiments.py e11 e12 ...
"""
import json
import os
import sys
import time
from pathlib import Path

import h5py
import importlib.util
import numpy as np
import torch

def load_variant_module(filename):
    path = ROOT / filename
    mod_name = Path(filename).stem.replace('-', '_')
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ROOT = Path(os.environ.get('BEAM_ROOT', '/Users/manitvig/Documents/codeworks/beam-bending-pinn'))
SCRATCH = Path(os.environ.get('BEAM_SCRATCH', '/Users/manitvig/.hermes/cache/scratch'))
sys.path.insert(0, str(ROOT / 'src'))

SEED = 2026
EPOCHS = 2500
LBFGS_ITERS = 100
ADAM_LR = 5e-4

DATASETS = {
    'baseline': ROOT / 'data' / 'cantilever_tipload.h5',
    'dense': ROOT / 'data' / 'cantilever_tipload_dense.h5',
    'many': ROOT / 'data' / 'cantilever_tipload_many.h5',
    'both': ROOT / 'data' / 'cantilever_tipload_both.h5',
    'xdense': ROOT / 'data' / 'cantilever_tipload_xdense.h5',
}

FROZEN = dict(pe=False, width=64, trainable=False, epochs=5000, lbfgs=200,
              weights={'field': 3.0, 'equilibrium': 1.0, 'constitutive': 1.0,
                       'dirichlet': 1.0, 'neumann': 1.0, 'sensor': 1.0})

CONFIGS = {
    # samples-only effect (coarse mesh, 24 loads)
    'e12': dict(dataset='many', device='cpu', **FROZEN),
    # MPS speed/determinism probe: same data, short schedule
    'e12m': dict(dataset='many', device='mps', pe=False, width=64, trainable=False, epochs=500, lbfgs=20, weights=FROZEN['weights']),
    # SA-PINN retry with more samples (user hypothesis), coarse mesh
    'e15': dict(dataset='many', device='cpu', pe=False, width=64, trainable=True,
                epochs=5000, lbfgs=200, weights=None),
    # mesh-only effect (dense mesh, 10 loads)
    'e11': dict(dataset='dense', device='cpu', **FROZEN),
    # both levers
    'e13': dict(dataset='both', device='cpu', **FROZEN),
    'e14': dict(dataset='both', device='mps', **FROZEN),
    # longer dense schedule: e11 curve still descending at 5000 epochs
    'e18': dict(dataset='dense', device='cpu', pe=False, width=64, trainable=False,
                epochs=10000, lbfgs=300, weights=FROZEN['weights']),
    # even denser mesh (200,20) + 16/4 split, 4-val magnitudes 30/50/70/90
    'e21': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='cpu',
                pe=False, width=64, trainable=False, epochs=5000, lbfgs=200,
                weights=FROZEN['weights']),
    'e21s': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='cpu',
                 pe=False, width=64, trainable=False, epochs=2000, lbfgs=100,
                 weights=FROZEN['weights']),
    # push the winner: xdense + long schedule
    'e22': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=64, trainable=False, epochs=10000, lbfgs=300,
                weights=FROZEN['weights']),
    # e23: noise-augmented training (cycle 0/1/3% channels), multi-channel evaluation
    'e23': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=64, trainable=False, epochs=10000, lbfgs=300,
                weights=FROZEN['weights'], resume=True, noise_augment=True,
                noise_channels=('noise_0pct', 'noise_1pct', 'noise_3pct'),
                eval_noise_channels=('noise_0pct', 'noise_1pct', 'noise_3pct')),
    # e24: capacity probe, width 128 (hidden-layer FLOPs 4x e22)
    'e24': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=128, trainable=False, epochs=10000, lbfgs=300,
                weights=FROZEN['weights'], resume=True),
    # e27: e22 schedule with cosine lr decay
    'e27': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=64, trainable=False, epochs=10000, lbfgs=300,
                weights=FROZEN['weights'], lr_cosine=True, resume=True),
    # SA-PINN long-budget retest at e22's schedule (tests the insufficient-training-time hypothesis)
    'e25': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=64, trainable=False, epochs=10000, lbfgs=300,
                weights=FROZEN['weights'], variant='src/beam_pinn/pinn/model-sapinn.py', resume=True),
    'e26': dict(dataset='xdense', val_magnitudes=(30.0, 50.0, 70.0, 90.0), device='auto',
                pe=False, width=64, trainable=True, epochs=10000, lbfgs=300,
                weights=None, resume=True),
    # per-point SA-PINN (paper mechanism) on dense mesh
    'e20': dict(dataset='dense', device='cpu', pe=False, width=64, trainable=False,
                epochs=5000, lbfgs=200, weights=FROZEN['weights'], variant='src/beam_pinn/pinn/model-sapinn.py', resume=True),
    # budget + samples control: both dataset, doubled schedule
    'e19': dict(dataset='both', device='cpu', pe=False, width=64, trainable=False,
                epochs=10000, lbfgs=300, weights=FROZEN['weights']),
    # SA-PINN on the richest dataset (long; launch deliberately)
    'e16': dict(dataset='both', device='cpu', pe=False, width=64, trainable=True,
                epochs=5000, lbfgs=200, weights=None),
}

# --- data: exec notebook cells 0-1, then optionally swap the dataset ---
nb = json.load(open(ROOT / 'notebooks' / 'train_pinn.ipynb'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
ns = {'__name__': '__main__'}
exec(code[0], ns)
exec(code[1], ns)
load_case = ns['load_case']


def split_dataset(path, val_mags=(50.0, 90.0)):
    """Validation = cases with magnitudes in val_mags; train = the rest."""
    with h5py.File(path, 'r') as h5:
        names = sorted(k for k in h5.keys() if k.startswith('case_'))
        magnitudes = {n: float(json.loads(h5[n].attrs['metadata'])['magnitude_N']) for n in names}
    val = [n for n in names if magnitudes[n] in val_mags]
    train = [n for n in names if magnitudes[n] not in val_mags]
    with h5py.File(path, 'r') as h5:
        train_cases = [load_case(h5, n) for n in train]
        val_cases = [load_case(h5, n) for n in val]
        chans = ('noise_0pct', 'noise_1pct', 'noise_3pct')
        for c in train_cases + val_cases:
            c['sensor_strain_channels'] = {ch: np.asarray(h5[c['name']]['sensors'][ch], dtype=np.float32)
                                           for ch in chans}
    return train_cases, val_cases


train_cases, val_cases = ns['train_cases'], ns['val_cases']
first = train_cases[0]
num_sensors = train_cases[0]['sensor_strain'].shape[0]


def rel_l2(pred, truth):
    return float(np.linalg.norm(pred - truth) / np.linalg.norm(truth))


def evaluate(model, device, channels=('noise_0pct',)):
    """Field rel-L2 per sensor-noise channel; per-case rows for the first channel."""
    out = {}
    per_case = []
    model.eval()
    all_cases = train_cases + val_cases
    saved = {c['name']: c['sensor_strain'] for c in all_cases}
    for ch in channels:
        for c in all_cases:
            c['sensor_strain'] = c['sensor_strain_channels'][ch]
        out_ch = {}
        for split, cases in (('train', train_cases), ('val', val_cases)):
            rows = []
            for c in cases:
                with torch.no_grad():
                    p = model(torch.as_tensor(c['coords'], dtype=torch.float32, device=device),
                              torch.as_tensor(c['sensor_strain'], dtype=torch.float32, device=device)).cpu().numpy()
                d = rel_l2(p[:, :2], c['displacement'])
                s = rel_l2(p[:, 2:], c['stress'])
                rows.append((d, s))
                if ch == channels[0]:
                    per_case.append((split, c['name'], round(d, 6), round(s, 6)))
            out_ch[split] = dict(disp=float(np.mean([r[0] for r in rows])),
                                 stress=float(np.mean([r[1] for r in rows])))
        out[ch] = out_ch
    for c in all_cases:
        c['sensor_strain'] = saved[c['name']]
    return out, per_case


def run(name):
    cfg = CONFIGS[name]
    ov = os.environ.get('RUN_CONFIG_OVERRIDE')
    if ov:
        cfg = {**cfg, **json.loads(ov)}
    dataset = cfg.get('dataset', 'baseline')
    epochs = int(cfg.get('epochs', EPOCHS))
    lbfgs_iters = int(cfg.get('lbfgs', LBFGS_ITERS))
    weights = cfg.get('weights')
    dev = cfg.get('device', 'cpu')
    if dev == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(dev)
    print(f'[{name}] device={device}', flush=True)
    global train_cases, val_cases, first, num_sensors
    if dataset != 'baseline':
        val_mags = tuple(float(v) for v in cfg.get('val_magnitudes', (50.0, 90.0)))
        train_cases, val_cases = split_dataset(DATASETS[dataset], val_mags)
        first = train_cases[0]
        num_sensors = train_cases[0]['sensor_strain'].shape[0]
    for c in train_cases + val_cases:
        if 'sensor_strain_channels' not in c:
            with h5py.File(DATASETS[dataset], 'r') as h5:
                c['sensor_strain_channels'] = {ch: np.asarray(h5[c['name']]['sensors'][ch], dtype=np.float32)
                                               for ch in ('noise_0pct', 'noise_1pct', 'noise_3pct')}
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    from beam_pinn.pinn import Model
    if cfg.get('variant'):
        mod = load_variant_module(cfg['variant'])
        ModelCls = mod.PerPointSAPinn
    else:
        ModelCls = Model
    model = ModelCls(num_sensors=num_sensors, E=first['E'], nu=first['nu'], L=first['L'],
                     H=first['H'], t=first['t'], P_ref=100.,
                     trainable_weights=cfg['trainable'], positional_encoding=cfg['pe'],
                     width=cfg['width']).to(device)
    if hasattr(model, 'prepare'):
        model.prepare(train_cases)  # register lambda params BEFORE the optimizer
    sensor_fit = np.stack([c['sensor_strain'] for c in train_cases])
    field_fit = np.concatenate([np.column_stack((c['displacement'], c['stress'])) for c in train_cases])
    model.fit_normalization(sensor_fit, field_fit)

    n_nodes = train_cases[0]['coords'].shape[0]
    print(f'[{name}] dataset={dataset} n_train={len(train_cases)} n_val={len(val_cases)} '
          f'nodes/case={n_nodes} width={cfg["width"]} trainable={cfg["trainable"]} '
          f'epochs={epochs} lbfgs={lbfgs_iters}', flush=True)
    # checkpoint-and-resume: periodic saves let a disconnected session continue
    resume_ckpt = SCRATCH / f'{name}_ckpt.pt'
    resume_sidecar = SCRATCH / f'{name}_resume.json'
    start_epoch = 20
    resumed = False
    if cfg.get('resume') and resume_sidecar.exists() and resume_ckpt.exists():
        ck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model = ModelCls(**ck['config'])
        model.load_state_dict(ck['state_dict'])
        model.to(device)
        start_epoch = int(json.loads(resume_sidecar.read_text())['epoch'])
        resumed = True
        print(f'[{name}] resuming from epoch {start_epoch} ({resume_ckpt})', flush=True)

    aug_channels = cfg.get('noise_channels') if cfg.get('noise_augment') else None
    saved_strain = None
    if aug_channels:
        saved_strain = {c['name']: c['sensor_strain'] for c in train_cases}
        print(f'[{name}] noise augmentation cycling {aug_channels} per epoch', flush=True)

    def set_aug(epoch):
        if aug_channels:
            ch = aug_channels[epoch % len(aug_channels)]
            for c in train_cases:
                c['sensor_strain'] = c['sensor_strain_channels'][ch]

    t0 = time.time()
    adam = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    save_every = cfg.get('save_every', 500)
    save_every = save_every if isinstance(save_every, int) else 500
    if resumed:
        print(f'[{name}] resuming: skipping warmup, starting at epoch {start_epoch}', flush=True)
    else:
        # 20 warmup epochs count toward the schedule; ETA from their measured cost
        for epoch in range(20):
            set_aug(epoch)
            adam.zero_grad(set_to_none=True)
            loss, _ = model.calculate_losses(train_cases, weights)
            loss.backward()
            adam.step()
        warm = (time.time() - t0) / 20.0
        print(f'[{name}] warmup done: {warm:.2f}s/epoch -> ETA ~{warm * (epochs - 20) / 3600:.2f} h '
              f'(plus ~{warm * lbfgs_iters * 2 / 60:.0f} min L-BFGS)', flush=True)
    t0 = time.time()
    sched = None
    if cfg.get('lr_cosine'):
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=max(epochs - 20, 1),
                                                           eta_min=ADAM_LR / 100.0)
        for _ in range(max(start_epoch - 20, 0)):
            sched.step()
        print(f'[{name}] cosine lr decay toward {ADAM_LR / 100.0:.1e}', flush=True)
    for epoch in range(start_epoch, epochs):
        set_aug(epoch)
        adam.zero_grad(set_to_none=True)
        loss, _ = model.calculate_losses(train_cases, weights)
        loss.backward()
        adam.step()
        if sched is not None:
            sched.step()
        if (epoch + 1) % save_every == 0:
            model.save(resume_ckpt)
            resume_sidecar.write_text(json.dumps({'epoch': epoch + 1}))
            print(f'[{name}] checkpoint+resume marker saved at epoch {epoch + 1}', flush=True)
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f'[{name}] epoch {epoch+1}/{epochs} total={loss.item():.4e} elapsed={time.time()-t0:.0f}s', flush=True)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=lbfgs_iters, line_search_fn='strong_wolfe')

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        loss, _ = model.calculate_losses(train_cases, weights)
        loss.backward()
        return loss

    lbfgs.step(closure)
    if saved_strain is not None:
        for c in train_cases:
            c['sensor_strain'] = saved_strain[c['name']]
    ckpt = SCRATCH / f'{name}.pt'
    model.save(ckpt)
    print(f'[{name}] checkpoint saved: {ckpt}', flush=True)
    eval_channels = tuple(cfg.get('eval_noise_channels', ('noise_0pct',)))
    metrics, per_case = evaluate(model, device, eval_channels)
    primary = eval_channels[0]
    for split, cname, d, s in per_case:
        print(f'  {split:5s} {cname} disp {d:.6f} stress {s:.6f}', flush=True)
    for ch, mm in metrics.items():
        print(f'[{name}] {ch}: train {mm["train"]["disp"]:.6f}/{mm["train"]["stress"]:.6f} '
              f'val {mm["val"]["disp"]:.6f}/{mm["val"]["stress"]:.6f}', flush=True)
    weights_out = {k: round(float(v), 4) for k, v in model.weight_report().items()}
    result = dict(name=name, cfg={k: v for k, v in cfg.items()}, dataset=dataset,
                  n_train=len(train_cases), n_val=len(val_cases),
                  epochs=epochs, lbfgs=lbfgs_iters,
                  seconds=round(time.time() - t0, 1), weights=weights_out,
                  per_case=per_case, per_channel=metrics,
                  train=metrics[primary]['train'], val=metrics[primary]['val'])
    with open(SCRATCH / 'exp_results.jsonl', 'a') as f:
        f.write(json.dumps(result) + '\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    for name in sys.argv[1:]:
        run(name)