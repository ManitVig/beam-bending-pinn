"""Axial/normal-strain ablation of the Go/Noh/Lim (2025) replica.

PRIMARY configuration: input_components=('exx', 'eyy') - both orthogonal normal strains at
each rosette. Retained variants: ('exx', 'eyy', 'exy') = original three-component baseline,
('exx',) = secondary longitudinal-only ablation. The shear-strain SENSOR INPUT is the only
ablated quantity; the internal constitutive/equilibrium calculations still predict and use
sigma_xy and the full strain tensor.

Noise robustness learnings incorporated here are to drop the near-zero-signal exy
sensor feature and optionally use per-feature standard-deviation input scaling.
Evaluation noise is component-wise, and audited L-BFGS status comes directly from
the parent trainer. This module imports, never modifies, the replica. Its five-loss
SA-PINN methodology and clean-train/noisy-eval protocol are unchanged.
"""
import importlib.util
from pathlib import Path
_REPLICA_PATH = Path(__file__).resolve().parent / 'model-paper-replica.py'  # same dir
_spec = importlib.util.spec_from_file_location('model_paper_replica', _REPLICA_PATH)
_replica = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_replica)

import numpy as np
import torch
from torch import nn

PaperReplicaModel = _replica.PaperReplicaModel
train_paper_replica = _replica.train_paper_replica
evaluate_replica = _replica.evaluate_replica
continue_lbfgs = _replica.continue_lbfgs
load_cases = _replica.load_cases
sample_collocation = _replica.sample_collocation
load_recovery_from_stress = _replica.load_recovery_from_stress
lbfgs_convergence_status = _replica.lbfgs_convergence_status
LBFGS_TOL_GRAD = _replica.LBFGS_TOL_GRAD
LBFGS_TOL_CHANGE = _replica.LBFGS_TOL_CHANGE
edge_quadrature = _replica.edge_quadrature

COMPONENT_INDEX = {'exx': 0, 'eyy': 1, 'exy': 2}

class AblatedModel(PaperReplicaModel):
    COMPONENT_INDEX = COMPONENT_INDEX

    def __init__(self, num_sensors=3, hidden_layers=6, width=30, E=70e9, nu=0.30,
                 L=1.0, H=0.1, t=0.01, P_ref=100.0, residual_scaling='minmax',
                 input_components=('exx', 'eyy'), sensor_scaling='minmax', dataset_name=None,
                 train_names=None, val_names=None, seed=None, adam_lr=None,
                 lambda_lr=None, adam_target=None, lbfgs_max_iter=None):
        components = tuple(input_components)
        if not components or any(c not in COMPONENT_INDEX for c in components) or len(set(components)) != len(components):
            raise ValueError('input_components must be non-empty, valid, and duplicate-free')
        if components == ('exy',):
            raise ValueError('input_components must include axial strains')
        if sensor_scaling not in ('minmax', 'std'):
            raise ValueError(f'unknown sensor_scaling: {sensor_scaling}')
        self.input_components = components
        self.comp_idx = tuple(COMPONENT_INDEX[c] for c in components)
        self.n_feat = num_sensors * len(self.comp_idx)
        super().__init__(num_sensors, hidden_layers, width, E, nu, L, H, t, P_ref, residual_scaling)
        dims = [2 + self.n_feat] + [width] * hidden_layers + [5]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self._buffers.pop('sensor_min'); self._buffers.pop('sensor_max')
        shape = (num_sensors, len(self.comp_idx))
        self.register_buffer('sensor_min', torch.full(shape, -self.eps_ref))
        self.register_buffer('sensor_max', torch.full(shape, self.eps_ref))
        self.register_buffer('sensor_mean', torch.zeros(shape))
        self.register_buffer('sensor_std', torch.ones(shape))
        self.sensor_scaling = sensor_scaling
        self.dataset_name = dataset_name
        self.train_names = train_names
        self.val_names = val_names
        self.seed = seed
        self.adam_lr = adam_lr
        self.lambda_lr = lambda_lr
        self.adam_target = adam_target
        self.lbfgs_max_iter = lbfgs_max_iter
        self.config = dict(num_sensors=num_sensors, hidden_layers=hidden_layers, width=width,
            E=E, nu=nu, L=L, H=H, t=t, P_ref=P_ref, residual_scaling=residual_scaling,
            input_components=list(components), sensor_scaling=sensor_scaling,
            dataset_name=dataset_name, train_names=list(train_names) if train_names is not None else None,
            val_names=list(val_names) if val_names is not None else None, seed=seed,
            adam_lr=adam_lr, lambda_lr=lambda_lr, adam_target=adam_target,
            lbfgs_max_iter=lbfgs_max_iter)

    def fit_normalization(self, sensor_readings, field_targets):
        s = torch.as_tensor(sensor_readings, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        f = torch.as_tensor(field_targets, dtype=self.field_min.dtype, device=self.field_min.device)
        if s.numel() == 0 or s.shape[-2:] != (self.num_sensors, 3): raise ValueError('sensor_readings must end in (num_sensors, 3)')
        if f.numel() == 0 or f.shape[-1:] != (5,): raise ValueError('field_targets must end in 5 components')
        s = s.reshape(-1, self.num_sensors, 3)[..., list(self.comp_idx)]
        f = f.reshape(-1, 5)
        if self.sensor_scaling == 'minmax':
            lo, hi = s.amin(0), s.amax(0)
            self.sensor_min.copy_(lo); self.sensor_max.copy_(torch.where(hi > lo, hi, lo + 1))
        else:
            mean, std = s.mean(0), s.std(0, unbiased=False)
            self.sensor_mean.copy_(mean); self.sensor_std.copy_(torch.where(std > 0, std, torch.ones_like(std)))
        flo, fhi = f.amin(0), f.amax(0)
        self.field_min.copy_(flo); self.field_max.copy_(torch.where(fhi > flo, fhi, flo + 1))
        return self

    def forward(self, coords, sensor_readings):
        c = torch.as_tensor(coords, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        shape = c.shape[:-1]; c = c.reshape(-1, 2)
        s = torch.as_tensor(sensor_readings, dtype=c.dtype, device=c.device).reshape(self.num_sensors, 3)
        s = s[:, list(self.comp_idx)]
        if self.sensor_scaling == 'minmax':
            sn = self._scale(s, self.sensor_min, self.sensor_max)
            sn = torch.where(self.sensor_max > self.sensor_min, sn, torch.zeros_like(sn))
        else:
            sn = (s - self.sensor_mean) / self.sensor_std
            sn = torch.where(self.sensor_std > 0, sn, torch.zeros_like(sn))
        sn = sn.reshape(1, -1).expand(len(c), -1)
        cn = self._scale(c, c.new_tensor([0., -self.H / 2]), c.new_tensor([self.L, self.H / 2]))
        y = self._unscale(self._net(torch.cat((cn, sn), -1)), self.field_min, self.field_max)
        return y.reshape(*shape, 5)

    def calculate_losses(self, cases):
        eq_s, const_s, dbc_s, nbc_s, data_s = _replica._residual_scales(self)
        terms = {k: [] for k in ('grad', 'const', 'dbc', 'nbc', 'data')}; unweighted = {k: [] for k in terms}
        for i, case in enumerate(cases):
            s = torch.as_tensor(case['sensor_strain'], dtype=self.sensor_min.dtype, device=self.sensor_min.device)
            ss = s[:, list(self.comp_idx)]
            c = torch.as_tensor(case['collocation_coords'], dtype=s.dtype, device=s.device).detach().clone().requires_grad_(True)
            def grad(v, coords): return torch.autograd.grad(v.sum(), coords, create_graph=True, retain_graph=True)[0]
            out = self(c, s); ux, uy, sx, sy, txy = out.unbind(-1)
            gux, guy = grad(ux,c), grad(uy,c); ex, ey, exy = self.strain_from_gradients(gux,guy)
            gsx,gsy,gt = grad(sx,c),grad(sy,c),grad(txy,c)
            eq=torch.stack(((gsx[:,0]+gt[:,1])/eq_s,(gt[:,0]+gsy[:,1])/eq_s),-1)
            constitutive=torch.stack(((sx-self.C*(ex+self.nu*ey))/const_s,(sy-self.C*(ey+self.nu*ex))/const_s,(txy-2*self.G*exy)/const_s),-1)
            mg=self.lambdas['grad'][i].square(); mc=self.lambdas['const'][i].square()
            terms['grad'].append(((eq*mg[:,None]).square().sum(-1)).mean()); terms['const'].append(((constitutive*mc[:,None]).square().sum(-1)).mean())
            unweighted['grad'].append(eq.square().sum(-1).mean()); unweighted['const'].append(constitutive.square().sum(-1).mean())
            d=self(torch.as_tensor(case['clamp_coords'],device=s.device,dtype=s.dtype),s); md=self.lambdas['dbc'][i].square()
            terms['dbc'].append(((d[:,:2]/dbc_s*md[:,None]).square().sum(-1)).mean()); unweighted['dbc'].append(((d[:,:2]/dbc_s)**2).sum(-1).mean())
            tc=torch.as_tensor(case['traction_coords'],device=s.device,dtype=s.dtype); tr=self(tc,s)[:,2:]
            n=torch.as_tensor(case['traction_normals'],device=s.device,dtype=s.dtype); target=torch.as_tensor(case['traction_targets'],device=s.device,dtype=s.dtype)
            pred=torch.stack((tr[:,0]*n[:,0]+tr[:,2]*n[:,1],tr[:,2]*n[:,0]+tr[:,1]*n[:,1]),-1); nr=(pred-target)/nbc_s; mn=self.lambdas['nbc'][i].square()
            terms['nbc'].append(((nr*mn[:,None]).square().sum(-1)).mean()); unweighted['nbc'].append(nr.square().sum(-1).mean())
            sc=torch.as_tensor(case['sensor_coords'],device=s.device,dtype=s.dtype).detach().clone().requires_grad_(True); so=self(sc,s)
            a,b=grad(so[:,0],sc),grad(so[:,1],sc); strain=torch.stack(self.strain_from_gradients(a,b),-1)[:,list(self.comp_idx)]
            dr=(strain-ss)/data_s; mda=self.lambdas['data'][i].square()
            terms['data'].append(((dr*mda[:,None]).square().sum(-1)).mean()); unweighted['data'].append(dr.square().sum(-1).mean())
        parts={k:torch.stack(v).mean() for k,v in terms.items()}; unw={k:torch.stack(v).mean() for k,v in unweighted.items()}; total=sum(parts.values())
        return total, {'total':total, **parts, 'unweighted':unw, 'unweighted_total':sum(unw.values())}

def evaluate_component_noise(model, train_cases, eval_cases, pct=3.0, realizations=5,
                             seed=2026, quadrature='simpson'):
    """Independent per-(case, sensor, component) measurement noise."""
    idx = list(model.comp_idx)
    sigma = (pct / 100.0) * torch.stack(
        [torch.as_tensor(c.get('noise_0pct', c['sensor_strain']))[:, idx]
         for c in train_cases]).std(0, unbiased=False).cpu().numpy()
    results = []
    for r in range(realizations):
        rng = np.random.default_rng(seed + r)
        noise = rng.normal(size=(len(eval_cases), *sigma.shape)) * sigma[None, ...]
        copies = []
        for i, case in enumerate(eval_cases):
            base = torch.as_tensor(case.get('noise_0pct', case['sensor_strain']))
            full = base.clone()
            full[:, idx] = full[:, idx] + torch.as_tensor(noise[i], dtype=full.dtype, device=full.device)
            cp = dict(case); cp['probe'] = full
            copies.append(cp)
        results.append(evaluate_replica(model, copies, noise_channel='probe',
                                        quadrature=quadrature)['pooled'])
    keys = ('disp', 'stress')
    return {'pooled_mean': {k: float(np.mean([x[k] for x in results])) for k in keys},
            'pooled_std': {k: float(np.std([x[k] for x in results])) for k in keys},
            'realizations': results, 'n_realizations': realizations, 'seed': seed,
            'pct': pct, 'sigma': sigma.tolist()}

_COMPAT_FIELDS = ('input_components', 'sensor_scaling', 'num_sensors', 'hidden_layers',
                  'width', 'dataset_name', 'train_names', 'val_names', 'seed', 'adam_lr',
                  'lambda_lr', 'adam_target', 'lbfgs_max_iter', 'residual_scaling')

def _ckpt_config(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ck, dict) and isinstance(ck.get('config'), dict):
        return ck['config']
    return {}  # legacy resume bundles carry no provenance

def assert_checkpoint_compatible(path, **intended):
    """Raise ValueError listing checkpoint fields that disagree with intended config."""
    cfg = _ckpt_config(path)
    if not cfg:
        print(f'[ablated] WARNING: {path} carries no recorded provenance (pre-provenance '
              'bundle); skipping validation. Shape mismatches still fail at load.')
        return True
    problems = []
    for key, want in intended.items():
        if key not in _COMPAT_FIELDS: continue
        have = cfg.get(key, '<missing>')
        ok = have != '<missing>' and list(have) == list(want) if key in ('input_components', 'train_names', 'val_names') else have == want
        if not ok: problems.append(f'{key}: checkpoint={have!r} intended={want!r}')
    if problems:
        raise ValueError('incompatible checkpoint for this configuration:\n  ' + '\n  '.join(problems) + '\nuse a distinct checkpoint/resume path per input configuration')
    return True

if __name__ == '__main__':
    torch.manual_seed(0)
    model = AblatedModel(hidden_layers=2, width=8, input_components=('exx',))
    cases = []
    for ci in range(2):
        col = torch.rand(64, 2) * torch.tensor([1.0, 0.1]) - torch.tensor([0.0, 0.05])
        cases.append(dict(
            name=f'case_{ci}',
            sensor_strain=torch.randn(3, 3) * 1e-4,
            collocation_coords=col,
            clamp_coords=torch.tensor([[0.0, 0.0], [0.0, 0.02]]),
            traction_coords=torch.tensor([[1.0, 0.0], [1.0, 0.02]]),
            traction_normals=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            traction_targets=torch.tensor([[0.0, -1e4], [0.0, -1e4]]),
            sensor_coords=torch.tensor([[0.2, 0.0], [0.5, 0.0], [0.8, 0.0]]),
            field_coords=torch.tensor([[0.1, 0.0], [0.7, 0.01], [1.0, -0.05],
                                       [1.0, 0.0], [1.0, 0.05]]),
            field_targets=torch.randn(5, 5) * 1e-3,
            P=100.0, t=0.01, L=1.0, H=0.1,
        ))
    model.fit_normalization(torch.stack([c['sensor_strain'] for c in cases]),
                            torch.stack([c['field_targets'] for c in cases]))
    model.prepare(cases)
    hist = train_paper_replica(model, cases, device='cpu', epochs=5, adam_target=1e-9,
                               lbfgs_max_iter=3, log_every=0, verbose=False)
    assert hist['gate'] == 'cap_reached' and 'lbfgs' in hist
    model.freeze_lambdas()
    res = evaluate_replica(model, cases)
    assert set(res['pooled']) == {'disp', 'stress'} and len(res['load_recovery']) == 2
    comp = evaluate_component_noise(model, cases, cases, realizations=2)
    assert set(comp['pooled_mean']) == {'disp', 'stress'}
    model.save('/tmp/ablated_selftest.pt')
    back = AblatedModel.load('/tmp/ablated_selftest.pt')
    assert back.input_components == model.input_components
    assert torch.equal(back.lambdas['data'].detach(), model.lambdas['data'].detach())
    print('ABLATED MODEL SELFTEST OK')
