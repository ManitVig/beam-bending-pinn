"""Paper-exact replica of Go, Noh & Lim (2025), MSSP 224:112009 (doi:10.1016/j.ymssp.2024.112009).

Replicates the paper's methodology *exactly*, adapted only where our cantilever geometry
differs. Deliberately diverges from the project's earlier architecture (which computed
physics residuals at interior FEA nodes and added a supervised full-field `field` loss the
paper does not have). Keep the two isolated: this module never imports the extended model.

Faithfulness map (paper section / equation -> implementation):

* Eqs. (9)-(16)   Five loss terms only - equilibrium (Eq. 11), constitutive (Eqs. 12-13),
                  Dirichlet (Eq. 14), Neumann (Eq. 15), sensor/data (Eq. 16). NO supervised
                  field loss. SA-PINN mask applied to the residual VECTOR before the squared
                  norm: term = mean_i || m(lambda_i) * r_i ||^2 with m(lambda) = lambda^2,
                  i.e. lambda^4 scaling per point (see 'mask convention' note below).
* Sec. 3.2.1      Collocation points X are sampled independently of the mesh and are
                  IDENTICAL across all load cases; PDE residuals (Eqs. 11-12) use autodiff
                  at those sampled points. DBC/NBC/data points come from the boundary and
                  sensor sets.
* Sec. 2.2        SA-PINN (McClenny & Braga-Neto, ref [19]): one trainable lambda per
                  training point per loss term, per load case; mask m(lambda) = lambda^2.
* Sec. 4          lambda initialised from U[0, 100]; Adam LR 5e-4 for model parameters and
                  5e-3 for the self-adaptive loss weights (gradient ASCENT on the weights);
                  Adam runs until the total loss EXCLUDING the weights reaches the target
                  (6e-4 for the plate example); thereafter the weights are FROZEN and only
                  the model parameters are updated with L-BFGS until convergence.
* Sec. 4          SiLU activation with layer-wise locally adaptive activation function
                  (L-LAAF, scaling factor n = 1, n learnable per layer); min-max
                  normalization of input and output features.
* Sec. 4.1        Capacity from their grid search: six hidden layers x 30 neurons.
                  Input (x, y, eps_s1..eps_sm) with rosettes of 3 components; outputs
                  (ux, uy, sx, sy, sxy).
* Sec. 3.1        Multi-case training: each loss term computed per load case, averaged
                  across cases, then the term averages summed.
* Eq. (20)        Test metric: relative L2 error on held-out load cases (fields), plus the
                  paper's inverse-problem headline: applied load recovered by integrating
                  the inferred traction on the Neumann boundary over the COMPLETE loaded
                  edge (Eq. 6), with Simpson quadrature on the uniform edge nodes.

Mask convention note: the published PDF text layer renders Eqs. (11)-(16) as
m(lambda) * || r ||^2 (mask outside the norm, lambda^2 scaling). The project directive for
this replica reads the mask as applied to the residual vector before the squared norm
(|| lambda^2 r ||^2 = lambda^4 || r ||^2); this implementation follows that reading and
tests/test_paper_replica.py pins the exponent. The alternative reading is one line away in
`calculate_losses` (apply lambda^2 to the per-point squared norm instead) should a future
audit overturn the reading.

Residual scaling configurations (`residual_scaling=` ctor kwarg, stored in `config`):
  * 'minmax' (default): residuals are divided by the min-max half-ranges fitted on the
    training data (fields) and on the training sensor readings (data term) - our
    instantiation of the paper's min-max normalization of inputs/outputs. The paper does
    not publish internal residual scaling; this mode is the closest faithful reading.
  * 'analytic': residuals divided by analytic reference scales (sigma_ref/L for
    equilibrium, sigma_ref for constitutive/Neumann, u_ref for Dirichlet, eps_ref for
    data). Provided for continuity with the project's earlier tables; NOT a claim of
    paper fidelity.
Both configurations keep the five-term objective and the Adam gate on the unweighted
(plain, mask-free) total loss; the documented Adam target is 6e-4 in both modes because
both are O(1)-scaled. Stopping criteria are reported by train():
{adam_converged, gate, lbfgs_converged, ...}; hitting the Adam iteration cap WITHOUT
meeting the target is reported as a FAILED gate, never silently frozen.

Strain convention: the CalculiX->HDF5 pipeline stores TENSOR shear (median
strain3/stress3 * G = 0.5000 on data/cantilever_tipload_dense.h5, i.e. tau = 2 G eps),
matching the autodiff tensor strain eps_xy = 1/2 (du/dy + dv/dx) used in Eq. (16). A
regression test in tests/test_paper_replica.py pins this ratio.

Standalone: imports torch only. Run
`python src/beam_pinn/pinn/model-paper-replica.py` for a self-test.
"""

from pathlib import Path

import torch
from torch import nn


def _residual_scales(model):
    """Return (eq, const, dbc, nbc, data) residual scales for the model's scaling mode."""
    if model.residual_scaling == 'analytic':
        return (model.sigma_ref / model.L, model.sigma_ref, model.u_ref,
                model.sigma_ref, model.eps_ref)
    hu = ((model.field_max[0] - model.field_min[0]) + (model.field_max[1] - model.field_min[1])) / 4.0
    hs = ((model.field_max[2] - model.field_min[2]) + (model.field_max[3] - model.field_min[3])
          + (model.field_max[4] - model.field_min[4])) / 6.0
    he = ((model.sensor_max - model.sensor_min) / 2.0).mean()
    return (2.0 * hs / model.L, hs, hu, hs, he)


def edge_quadrature(y, f, method='simpson'):
    """Integrate f(y) over a uniform 1-D grid with simpson (default) or trapezoid rule.

    Simpson is exact for cubics and is the appropriate quadrature for the quadratic
    CPS8 edge nodes; trapezoid is the fallback when the node count is even. Returns the
    integral (force per unit thickness).
    """
    y = torch.as_tensor(y, dtype=torch.float64)
    f = torch.as_tensor(f, dtype=torch.float64)
    if y.ndim != 1 or y.shape[0] != f.shape[0]:
        raise ValueError('y and f must be matching 1-D tensors')
    # edge sets are tiny; canonicalise to y's device so CPU coords + CUDA stresses work
    f = f.to(y.device)
    n = y.shape[0]
    if n < 2:
        raise ValueError('need at least two edge nodes')
    if method not in ('simpson', 'trapezoid'):
        raise ValueError(f'unknown quadrature method: {method}')
    if method == 'simpson' and n % 2 == 0:
        method = 'trapezoid'  # even node count: Simpson needs an odd node count
    if method == 'simpson':
        dy = (y[-1] - y[0]) / (n - 1)
        if not torch.allclose(torch.diff(y), torch.full((n - 1,), float(dy), dtype=y.dtype),
                              rtol=1e-6, atol=1e-12):
            raise ValueError('edge nodes are not uniformly spaced')
        w = torch.ones(n, dtype=torch.float64, device=f.device)
        w[1:-1:2] = 4.0
        w[2:-1:2] = 2.0
        return float((w * f).sum()) * float(dy) / 3.0
    # trapezoid with per-interval panel widths: exact for linear f on any grid
    seg = torch.diff(y)
    return float((seg * (f[:-1] + f[1:]) / 2.0).sum())


class PaperReplicaModel(nn.Module):
    """PINN-based surrogate model of Go et al. (2025), Secs. 2-4."""

    def __init__(self, num_sensors=3, hidden_layers=6, width=30, E=70e9, nu=0.30,
                 L=1.0, H=0.1, t=0.01, P_ref=100.0, residual_scaling='minmax'):
        super().__init__()
        if residual_scaling not in ('minmax', 'analytic'):
            raise ValueError(f'unknown residual_scaling: {residual_scaling}')
        self.config = dict(num_sensors=num_sensors, hidden_layers=hidden_layers, width=width,
                           E=E, nu=nu, L=L, H=H, t=t, P_ref=P_ref,
                           residual_scaling=residual_scaling)
        self.residual_scaling = residual_scaling
        self.num_sensors, self.E, self.nu = num_sensors, E, nu
        self.L, self.H, self.t = L, H, t
        I = t * H ** 3 / 12
        self.u_ref = P_ref * L ** 3 / (3 * E * I)
        self.eps_ref = P_ref * L * H / (2 * E * I)
        self.sigma_ref = E * self.eps_ref
        self.G = E / (2 * (1 + nu))
        self.C = E / (1 - nu ** 2)
        self.register_buffer('sensor_min', torch.full((num_sensors, 3), -self.eps_ref))
        self.register_buffer('sensor_max', torch.full((num_sensors, 3), self.eps_ref))
        self.register_buffer('field_min', torch.tensor([-self.u_ref, -self.u_ref,
                                                        -self.sigma_ref, -self.sigma_ref,
                                                        -self.sigma_ref]))
        self.register_buffer('field_max', -self.field_min.clone())
        dims = [2 + num_sensors * 3] + [width] * hidden_layers + [5]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        # L-LAAF: one learnable scale n per hidden layer, n=1 at init (paper Sec. 4).
        self.laaf = nn.Parameter(torch.ones(hidden_layers))

    # ---------------- normalization (min-max, paper Sec. 4) ----------------
    def fit_normalization(self, sensor_readings, field_targets):
        s = torch.as_tensor(sensor_readings, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        f = torch.as_tensor(field_targets, dtype=self.field_min.dtype, device=self.field_min.device)
        if s.numel() == 0 or s.shape[-2:] != (self.num_sensors, 3):
            raise ValueError('sensor_readings must end in (num_sensors, 3)')
        if f.numel() == 0 or f.shape[-1:] != (5,):
            raise ValueError('field_targets must end in 5 components')
        s = s.reshape(-1, self.num_sensors, 3)
        f = f.reshape(-1, 5)
        slo, shi = s.amin(0), s.amax(0)
        flo, fhi = f.amin(0), f.amax(0)
        self.sensor_min.copy_(slo)
        self.sensor_max.copy_(torch.where(shi > slo, shi, slo + 1))
        self.field_min.copy_(flo)
        self.field_max.copy_(torch.where(fhi > flo, fhi, flo + 1))
        return self

    @staticmethod
    def _scale(x, lo, hi):
        return 2 * (x - lo) / (hi - lo) - 1

    @staticmethod
    def _unscale(x, lo, hi):
        return lo + (x + 1) * (hi - lo) / 2

    def _net(self, features):
        x = features
        for i, lin in enumerate(self.lins[:-1]):
            x = torch.nn.functional.silu(self.laaf[i] * lin(x))
        return self.lins[-1](x)

    def forward(self, coords, sensor_readings):
        c = torch.as_tensor(coords, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        shape = c.shape[:-1]
        c = c.reshape(-1, 2)
        s = torch.as_tensor(sensor_readings, dtype=c.dtype, device=c.device).reshape(self.num_sensors, 3)
        sn = self._scale(s, self.sensor_min, self.sensor_max)
        sn = torch.where(self.sensor_max > self.sensor_min, sn, torch.zeros_like(sn)).reshape(1, -1).expand(len(c), -1)
        cn = self._scale(c, c.new_tensor([0., -self.H / 2]), c.new_tensor([self.L, self.H / 2]))
        y = self._unscale(self._net(torch.cat((cn, sn), -1)), self.field_min, self.field_max)
        return y.reshape(*shape, 5)

    @staticmethod
    def strain_from_gradients(grad_ux, grad_uy):
        return grad_ux[..., 0], grad_uy[..., 1], .5 * (grad_ux[..., 1] + grad_uy[..., 0])

    # ---------------- SA-PINN weights (Eqs. 9-16, Sec. 4) ----------------
    def prepare(self, cases, seed=2026):
        """Allocate one lambda per (case, term, point); U[0,100] init (paper Sec. 4)."""
        torch.manual_seed(seed)
        if not cases:
            raise ValueError('cases must not be empty')
        shapes = {
            'grad': (len(cases), len(cases[0]['collocation_coords'])),
            'const': (len(cases), len(cases[0]['collocation_coords'])),
            'dbc': (len(cases), len(cases[0]['clamp_coords'])),
            'nbc': (len(cases), len(cases[0]['traction_coords'])),
            'data': (len(cases), len(cases[0]['sensor_coords'])),
        }
        for key, shape in shapes.items():
            for case in cases:
                got = {'grad': len(case['collocation_coords']), 'const': len(case['collocation_coords']),
                       'dbc': len(case['clamp_coords']), 'nbc': len(case['traction_coords']),
                       'data': len(case['sensor_coords'])}[key]
                if got != shape[1]:
                    raise ValueError(f'point-count mismatch for {key}: {got} != {shape[1]}')
        gen = torch.Generator().manual_seed(seed)
        self.lambdas = nn.ParameterDict()
        for key, shape in shapes.items():
            self.lambdas[key] = nn.Parameter(torch.empty(shape).uniform_(0.0, 100.0, generator=gen))
        return self

    def lam_params(self):
        return list(self.lambdas.parameters())

    def theta_params(self):
        lam = {id(p) for p in self.lam_params()}
        return [p for p in self.parameters() if id(p) not in lam]

    def freeze_lambdas(self):
        for p in self.lam_params():
            p.requires_grad_(False)

    def lambda_report(self):
        return {k: (float(v.detach().mean()), float(v.detach().min()),
                    float(v.detach().max())) for k, v in self.lambdas.items()}

    # ---------------- losses (Eqs. 11-16; per case, averaged, summed: Sec. 3.1) -------
    def calculate_losses(self, cases):
        eq_s, const_s, dbc_s, nbc_s, data_s = _residual_scales(self)
        terms = {k: [] for k in ('grad', 'const', 'dbc', 'nbc', 'data')}
        unweighted = {k: [] for k in terms}
        for i, case in enumerate(cases):
            s = torch.as_tensor(case['sensor_strain'], dtype=self.sensor_min.dtype, device=self.sensor_min.device)
            c = torch.as_tensor(case['collocation_coords'], dtype=s.dtype,
                                device=s.device).detach().clone().requires_grad_(True)

            def grad(v, coords):
                return torch.autograd.grad(v.sum(), coords, create_graph=True, retain_graph=True)[0]

            out = self(c, s)
            ux, uy, sx, sy, txy = out.unbind(-1)
            gux, guy = grad(ux, c), grad(uy, c)
            ex, ey, exy = self.strain_from_gradients(gux, guy)
            gsx, gsy, gt = grad(sx, c), grad(sy, c), grad(txy, c)
            eq = torch.stack(((gsx[:, 0] + gt[:, 1]) / eq_s,
                              (gt[:, 0] + gsy[:, 1]) / eq_s), -1)
            constitutive = torch.stack(((sx - self.C * (ex + self.nu * ey)) / const_s,
                                        (sy - self.C * (ey + self.nu * ex)) / const_s,
                                        (txy - 2 * self.G * exy) / const_s), -1)
            # mask applied to the residual VECTOR before the squared norm (Eqs. 11-16):
            # || m(lambda) r ||^2 with m(lambda) = lambda^2  ->  lambda^4 scaling
            mg = self.lambdas['grad'][i].square()
            mc = self.lambdas['const'][i].square()
            terms['grad'].append(((eq * mg[:, None]).square().sum(-1)).mean())
            terms['const'].append(((constitutive * mc[:, None]).square().sum(-1)).mean())
            unweighted['grad'].append(eq.square().sum(-1).mean())
            unweighted['const'].append(constitutive.square().sum(-1).mean())

            d = self(torch.as_tensor(case['clamp_coords'], device=s.device, dtype=s.dtype), s)
            dbc_res = ((d[:, :2] / dbc_s) ** 2).sum(-1)
            md = self.lambdas['dbc'][i].square()
            terms['dbc'].append(((torch.stack((d[:, 0] / dbc_s, d[:, 1] / dbc_s), -1) * md[:, None])
                                 .square().sum(-1)).mean())
            unweighted['dbc'].append(dbc_res.mean())

            tc = torch.as_tensor(case['traction_coords'], device=s.device, dtype=s.dtype)
            tr = self(tc, s)[:, 2:]
            n = torch.as_tensor(case['traction_normals'], device=s.device, dtype=s.dtype)
            target = torch.as_tensor(case['traction_targets'], device=s.device, dtype=s.dtype)
            pred = torch.stack((tr[:, 0] * n[:, 0] + tr[:, 2] * n[:, 1],
                                tr[:, 2] * n[:, 0] + tr[:, 1] * n[:, 1]), -1)
            nbc_res = (((pred - target) / nbc_s) ** 2).sum(-1)
            mn = self.lambdas['nbc'][i].square()
            terms['nbc'].append((((pred - target) / nbc_s * mn[:, None]).square().sum(-1)).mean())
            unweighted['nbc'].append(nbc_res.mean())

            sc = torch.as_tensor(case['sensor_coords'], device=s.device,
                                 dtype=s.dtype).detach().clone().requires_grad_(True)
            ss = self(sc, s)
            a, b = grad(ss[:, 0], sc), grad(ss[:, 1], sc)
            strain = torch.stack(self.strain_from_gradients(a, b), -1)
            data_res = (((strain - s) / data_s) ** 2).sum(-1)
            mda = self.lambdas['data'][i].square()
            terms['data'].append((((strain - s) / data_s * mda[:, None]).square().sum(-1)).mean())
            unweighted['data'].append(data_res.mean())

        # average each term across load cases, then sum (paper Sec. 3.1)
        parts = {k: torch.stack(v).mean() for k, v in terms.items()}
        unw = {k: torch.stack(v).mean() for k, v in unweighted.items()}
        total = sum(parts.values())
        unweighted_total = sum(unw.values())
        return total, {'total': total, **parts, 'unweighted': unw,
                       'unweighted_total': unweighted_total}

    # ---------------- checkpoints ----------------
    def save(self, path):
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': self.config, 'state_dict': self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location=None):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**ck['config'])
        sd = ck['state_dict']
        lam_keys = [k for k in sd if k.startswith('lambdas.')]
        if lam_keys:
            # fresh instances own no lambdas until prepare(); restore them from the checkpoint
            model.lambdas = nn.ParameterDict()
            for k in lam_keys:
                model.lambdas[k.split('.', 1)[1]] = nn.Parameter(sd[k].clone())
        model.load_state_dict(sd)
        return model.to(map_location) if map_location is not None else model


LBFGS_TOL_GRAD = 1e-7    # torch.optim.LBFGS defaults, stated explicitly for the audit
LBFGS_TOL_CHANGE = 1e-9


def lbfgs_convergence_status(loss_start, loss_final, loss_best, grad_inf, grad_l2,
                             n_evals, max_iter, rel_tol=1e-3,
                             tol_grad=LBFGS_TOL_GRAD, tol_change=LBFGS_TOL_CHANGE):
    """Classify an L-BFGS run; a loss increase is NEVER convergence.

    The historical test `drop <= rel_tol` misclassified worsening runs (a negative drop
    satisfies it). Statuses: converged_stationary (gradient norm under tolerance),
    loss_increased, stalled_or_line_search_failed (little reduction, large gradient),
    budget_exhausted, stopped_early. Closure evals are line-search calls, not optimizer
    iterations, so they are reported separately from max_iter.
    """
    denom = max(abs(loss_start), 1e-30)
    rel_drop = (loss_start - loss_final) / denom
    abs_drop = loss_start - loss_final
    if rel_drop < 0:
        status = 'loss_increased'
    elif grad_inf <= tol_grad:
        status = 'converged_stationary'
    elif rel_drop <= rel_tol:
        status = 'stalled_or_line_search_failed'
    elif n_evals >= max_iter:
        status = 'budget_exhausted'
    else:
        status = 'stopped_early'
    converged = status == 'converged_stationary'
    return {'status': status, 'converged': bool(converged),
            'relative_drop': rel_drop, 'absolute_drop': abs_drop,
            'loss_start': loss_start, 'loss_final': loss_final, 'loss_best': loss_best,
            'grad_inf': grad_inf, 'grad_l2': grad_l2,
            'closure_evals': n_evals, 'max_iter': max_iter,
            'budget_exhausted': bool(n_evals >= max_iter),
            'torch_tolerances': {'tolerance_grad': tol_grad, 'tolerance_change': tol_change}}


class NonFiniteLossError(RuntimeError):
    """Raised from an L-BFGS closure when the objective becomes non-finite.

    torch.optim.LBFGS runs with line_search_fn=None by default (fixed-step moves), so a
    stiff loss can overshoot into non-finite parameters; without a guard every later
    closure eval is NaN and the run silently corrupts the checkpoint. Raising from the
    closure aborts the optimizer at the first non-finite eval.
    """


def _lbfgs_stop_reason(opt, model, cases, conv, tol_grad, tol_change):
    """Attribute torch LBFGS's internal stopping condition after a run.

    Mirrors the checks in torch/optim/lbfgs.py `_step` (directional derivative vs
    -tolerance_change, gradient tolerance, parameter step |d*t| vs tolerance_change,
    function change |loss - prev_loss| vs tolerance_change) using the optimizer state
    torch retains after the run (d, t, prev_loss). Attribution must never break the
    training run: any failure degrades to an 'unattributed' string.
    """
    status = conv['status']
    if status == 'loss_nonfinite':
        return 'loss_nonfinite'
    if status == 'budget_exhausted':
        return 'iteration_budget'
    if status == 'converged_stationary':
        return 'gradient_tolerance'
    if status == 'loss_increased':
        return 'loss_increase'
    if status == 'stalled_or_line_search_failed':
        return 'stalled_or_line_search_failed'
    state = next((s for s in opt.state.values()
                  if isinstance(s, dict) and 'prev_loss' in s and 'd' in s), None)
    if state is None:
        return 'unattributed_no_state'
    try:
        for p in model.theta_params():
            p.grad = None
        loss, _ = model.calculate_losses(cases)
        loss.backward()
        g = torch.cat([p.grad.reshape(-1) for p in model.theta_params()])
        d = state['d'].to(g.dtype)
        t = state['t']
        if float(g.dot(d)) > -tol_change:
            return 'directional_derivative_not_descent'
        if float((d * t).abs().max()) <= tol_change:
            return 'parameter_step_below_tolerance_change'
        if abs(float(loss.detach()) - float(state['prev_loss'])) < tol_change:
            return 'function_change_below_tolerance_change'
        return 'unattributed'
    except Exception as exc:  # pragma: no cover - defensive
        return f'unattributed_error:{type(exc).__name__}'


def train_paper_replica(model, train_cases, device, epochs=20000, adam_target=6e-4,
                        adam_lr=5e-4, lambda_lr=5e-3, lbfgs_max_iter=500, log_every=100,
                        seed=2026, lbfgs_rel_tol=1e-3, verbose=True,
                        checkpoint_every=0, resume_path=None,
                        lbfgs_line_search='strong_wolfe'):
    """Paper Sec. 4 recipe: Adam(theta, 5e-4) + Adam-ascent(lambda, 5e-3) until the
    weight-excluding total loss <= adam_target, then freeze lambda and L-BFGS on theta.

    Returns a status dict. Hitting the Adam iteration cap WITHOUT meeting adam_target is
    reported as a FAILED gate (adam_converged=False, gate='cap_reached'); it is never
    presented as convergence. L-BFGS convergence is reported from the closure loss drop.
    """
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if verbose:
        print(f'[replica] device={device} scaling={model.residual_scaling} '
              f'theta_params={sum(p.numel() for p in model.theta_params())} '
              f'lambda_params={sum(p.numel() for p in model.lam_params())}', flush=True)
    opt_theta = torch.optim.Adam(model.theta_params(), lr=adam_lr)
    opt_lambda = torch.optim.Adam(model.lam_params(), lr=lambda_lr)
    frozen = False
    history = []
    adam_converged = False
    adam_iters = 0
    start_it = 0
    if checkpoint_every and resume_path is None:
        raise ValueError('checkpoint_every requires a resume_path')
    if resume_path is not None and Path(resume_path).exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt_theta.load_state_dict(ck['opt_theta'])
        opt_lambda.load_state_dict(ck['opt_lambda'])
        start_it = int(ck['it']) + 1
        history = [tuple(h) for h in ck['history']]
        adam_converged = bool(ck['adam_converged'])
        adam_iters = int(ck['adam_iters'])
        frozen = adam_converged
        if frozen:
            model.freeze_lambdas()
        if verbose:
            print(f'[replica] resuming from checkpoint {resume_path} at iter {start_it}',
                  flush=True)
    for it in range(start_it, epochs):
        if adam_converged:
            break
        total, parts = model.calculate_losses(train_cases)
        opt_theta.zero_grad(set_to_none=True)
        opt_lambda.zero_grad(set_to_none=True)
        total.backward()
        for p in model.lam_params():          # gradient ASCENT on the weights (Sec. 4)
            p.grad = -p.grad
        opt_theta.step()
        opt_lambda.step()
        unw = float(parts['unweighted_total'].detach())
        history.append((it, float(parts['total'].detach()), unw))
        if not frozen and unw <= adam_target:
            model.freeze_lambdas()
            frozen = True
            adam_converged = True
            adam_iters = it + 1
            if verbose:
                print(f'[replica] Adam gate met at iter {it}: weight-excluding total '
                      f'{unw:.3e} <= {adam_target:.1e}; lambdas frozen', flush=True)
            break
        if log_every and (it + 1) % log_every == 0 and verbose:
            print(f'[replica] iter {it + 1} total={float(parts["total"].detach()):.4e} '
                  f'unweighted={unw:.4e}', flush=True)
        if checkpoint_every and (it + 1) % checkpoint_every == 0:
            torch.save({'model': model.state_dict(),
                        'opt_theta': opt_theta.state_dict(),
                        'opt_lambda': opt_lambda.state_dict(),
                        'it': it, 'history': history,
                        'adam_converged': adam_converged, 'adam_iters': adam_iters,
                        'config': model.config},
                       resume_path)
            if verbose:
                print(f'[replica] checkpoint at iter {it + 1} -> {resume_path}', flush=True)
    if not adam_converged:
        adam_iters = epochs
        model.freeze_lambdas()
        if verbose:
            print(f'[replica] FAILED CONVERGENCE GATE: Adam cap ({epochs}) reached with '
                  f'weight-excluding total {history[-1][2]:.3e} > {adam_target:.1e}; '
                  'lambdas frozen for L-BFGS but the run did NOT meet the paper gate',
                  flush=True)
    # L-BFGS on model parameters only, lambdas frozen (paper Sec. 4 freezing strategy)
    losses = []

    def closure():
        opt_theta.zero_grad(set_to_none=True)
        loss, _ = model.calculate_losses(train_cases)
        if not torch.isfinite(loss):
            losses.append(float('nan'))
            raise NonFiniteLossError('L-BFGS objective became non-finite')
        loss.backward()
        losses.append(float(loss.detach()))
        return loss

    lbfgs = torch.optim.LBFGS(model.theta_params(), max_iter=lbfgs_max_iter,
                              history_size=100, tolerance_grad=LBFGS_TOL_GRAD,
                              tolerance_change=LBFGS_TOL_CHANGE,
                              line_search_fn=lbfgs_line_search)
    total, _ = model.calculate_losses(train_cases)
    lbfgs_loss_start = float(total.detach())
    lbfgs_nonfinite = False
    try:
        lbfgs.step(closure)
    except NonFiniteLossError:
        lbfgs_nonfinite = True
    lbfgs_loss_end = losses[-1] if losses else lbfgs_loss_start
    lbfgs_loss_best = min(losses) if losses else lbfgs_loss_start
    grads = [pp.grad for pp in model.theta_params() if pp.grad is not None]
    grad_inf = max(float(g.abs().max()) for g in grads) if grads else float('inf')
    grad_l2 = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else float('inf')
    conv = lbfgs_convergence_status(lbfgs_loss_start, lbfgs_loss_end, lbfgs_loss_best,
                                    grad_inf, grad_l2, len(losses), lbfgs_max_iter,
                                    rel_tol=lbfgs_rel_tol)
    if lbfgs_nonfinite:
        conv['status'] = 'loss_nonfinite'
        conv['converged'] = False
    conv['line_search'] = lbfgs_line_search
    conv['stop_reason'] = _lbfgs_stop_reason(lbfgs, model, train_cases, conv,
                                             LBFGS_TOL_GRAD, LBFGS_TOL_CHANGE)
    conv['loss_trace_tail'] = [float(v) for v in losses[-12:]]
    lbfgs_converged = conv['converged']
    if verbose:
        print(f'[replica] L-BFGS done ({len(losses)} closure evals); loss '
              f'{lbfgs_loss_start:.4e} -> {lbfgs_loss_end:.4e} (rel drop '
              f'{conv["relative_drop"]:.2e}); status={conv["status"]} '
              f'stop_reason={conv["stop_reason"]} '
              f'grad_inf={grad_inf:.3e}; converged={lbfgs_converged}; lambda means='
              f'{ {k: round(v[0], 3) for k, v in model.lambda_report().items()} }', flush=True)
    return {'adam_converged': adam_converged, 'adam_iters': adam_iters,
            'adam_target': adam_target,
            'gate': 'ok' if adam_converged else 'cap_reached',
            'unweighted_at_freeze': history[-1][2] if history else None,
            'lbfgs_converged': lbfgs_converged, 'lbfgs_evals': len(losses),
            'lbfgs_loss_start': lbfgs_loss_start, 'lbfgs_loss_end': lbfgs_loss_end,
            'lbfgs_rel_drop': conv['relative_drop'], 'lbfgs': conv,
            'lbfgs_nonfinite': lbfgs_nonfinite, 'history': history}


def sample_collocation(L, H, n_collocation, seed=2026):
    """Mesh-independent collocation points, IDENTICAL across load cases (paper Sec. 3.2.1).

    Deterministic in (L, H, n_collocation, seed) so a recovery cell regenerates exactly the
    points a training run used. Returns a float64 (n_collocation, 2) array.
    """
    import numpy as np
    gen = np.random.default_rng(seed)
    col = gen.uniform([0.0, -H / 2], [L, H / 2], size=(n_collocation, 2))
    return col.astype(np.float64)


def load_cases(h5_path, names, collocation=None, train_noise='noise_0pct'):
    """Build case dicts from a CalculiX HDF5 dataset (single source of truth for notebooks).

    Keys per case: name, P, L, H, t, E, nu, sensor_strain (train_noise channel), sensor_coords,
    field_coords, field_targets, clamp_coords, traction_coords, traction_normals,
    traction_targets, plus every noise channel. `collocation` (if given) is assigned to every
    case unchanged; otherwise n_collocation sampling happens in the caller via
    sample_collocation and passed in, keeping one shared collocation set per run.
    """
    import json

    import h5py
    import numpy as np
    cases = []
    with h5py.File(h5_path, 'r') as h5:
        for name in names:
            g = h5[name]
            coords = np.asarray(g['coords'], dtype=np.float64)
            displacement = np.asarray(g['displacement'], dtype=np.float64)[:, :2]
            stress = np.asarray(g['stress'], dtype=np.float64)[:, [0, 1, 3]]
            indices = np.asarray(g['sensors/node_indices'], dtype=np.int64)
            meta = json.loads(g.attrs['metadata'])
            if meta['load_type'] != 'point_y':
                raise ValueError(f"{name}: expected load_type='point_y'")
            P = float(meta['magnitude_N'])
            E, nu = float(meta['material']['E']), float(meta['material']['nu'])
            L, H, t = (float(meta['geometry'][k]) for k in ('L', 'H', 't'))
            tol = max(L, H) * 1e-9
            x, y = coords[:, 0], coords[:, 1]
            clamp = np.isclose(x, 0.0, atol=tol, rtol=0)
            top = np.isclose(y, H / 2, atol=tol, rtol=0) & (x > tol) & (x < L - tol)
            bottom = np.isclose(y, -H / 2, atol=tol, rtol=0) & (x > tol) & (x < L - tol)
            right = np.isclose(x, L, atol=tol, rtol=0) & (np.abs(y) < H / 2 - tol)
            traction_coords = np.concatenate((coords[top], coords[bottom], coords[right]))
            normals = np.concatenate((np.tile([0., 1.], (top.sum(), 1)),
                                      np.tile([0., -1.], (bottom.sum(), 1)),
                                      np.tile([1., 0.], (right.sum(), 1))))
            targets = np.zeros((len(traction_coords), 2))
            targets[-right.sum():, 1] = -P / (t * H)
            case = {'name': name, 'P': P, 'L': L, 'H': H, 't': t, 'E': E, 'nu': nu,
                    'sensor_strain': np.asarray(g['sensors/noise_0pct'], dtype=np.float64),
                    'sensor_coords': coords[indices],
                    'field_coords': coords, 'field_targets': np.column_stack((displacement, stress)),
                    'clamp_coords': coords[clamp], 'traction_coords': traction_coords,
                    'traction_normals': normals, 'traction_targets': targets}
            for ch in ('noise_0pct', 'noise_1pct', 'noise_3pct'):
                case[ch] = np.asarray(g['sensors'][ch], dtype=np.float64)
            case['sensor_strain'] = case[train_noise]
            if collocation is not None:
                case['collocation_coords'] = collocation
            cases.append(case)
    return cases


def continue_lbfgs(model, train_cases, max_iter=2000, rel_tol=1e-3, verbose=True,
                   lbfgs_line_search='strong_wolfe'):
    """Extend the frozen-weight L-BFGS stage from a restored checkpoint.

    The paper refines with L-BFGS until convergence; a session cap can truncate that stage.
    This resumes it on the same frozen lambdas and reports its own convergence status.
    """
    if any(p.requires_grad for p in model.lam_params()):
        model.freeze_lambdas()
    losses = []

    def closure():
        for p in model.theta_params():
            if p.grad is not None:
                p.grad = None
        loss, _ = model.calculate_losses(train_cases)
        if not torch.isfinite(loss):
            losses.append(float('nan'))
            raise NonFiniteLossError('L-BFGS objective became non-finite')
        loss.backward()
        losses.append(float(loss.detach()))
        return loss

    opt = torch.optim.LBFGS(model.theta_params(), max_iter=max_iter, history_size=100,
                            tolerance_grad=LBFGS_TOL_GRAD, tolerance_change=LBFGS_TOL_CHANGE,
                            line_search_fn=lbfgs_line_search)
    loss0, _ = model.calculate_losses(train_cases)
    start = float(loss0.detach())
    nonfinite = False
    try:
        opt.step(closure)
    except NonFiniteLossError:
        nonfinite = True
    end = losses[-1] if losses else start
    best = min(losses) if losses else start
    grads = [pp.grad for pp in model.theta_params() if pp.grad is not None]
    grad_inf = max(float(g.abs().max()) for g in grads) if grads else float('inf')
    grad_l2 = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else float('inf')
    conv = lbfgs_convergence_status(start, end, best, grad_inf, grad_l2, len(losses),
                                    max_iter, rel_tol=rel_tol)
    if nonfinite:
        conv['status'] = 'loss_nonfinite'
        conv['converged'] = False
    conv['line_search'] = lbfgs_line_search
    conv['stop_reason'] = _lbfgs_stop_reason(opt, model, train_cases, conv,
                                             LBFGS_TOL_GRAD, LBFGS_TOL_CHANGE)
    conv['loss_trace_tail'] = [float(v) for v in losses[-12:]]
    if verbose:
        print(f'[replica] continued L-BFGS ({len(losses)} closure evals); loss '
              f'{start:.4e} -> {end:.4e} (rel drop {conv["relative_drop"]:.2e}); '
              f'status={conv["status"]} stop_reason={conv["stop_reason"]} '
              f'grad_inf={grad_inf:.3e}; '
              f'converged={conv["converged"]}', flush=True)
    return {'lbfgs_converged': conv['converged'], 'lbfgs_evals': len(losses),
            'lbfgs_loss_start': start, 'lbfgs_loss_end': end,
            'lbfgs_rel_drop': conv['relative_drop'], 'lbfgs': conv,
            'lbfgs_nonfinite': nonfinite}


def load_recovery_from_stress(coords, sxy_edge, thickness, method='simpson'):
    """Applied-load magnitude from the y-traction on a complete x-normal loaded edge.

    t = sigma . n_hat with n_hat = (1, 0) gives t_y = sxy; F = int t_y dy * thickness.
    `coords` are the (x, y) edge nodes (complete edge, corners included), sorted or not.
    """
    # edge sets are tiny: evaluate the quadrature on CPU regardless of caller device
    coords = torch.as_tensor(coords, dtype=torch.float64).cpu()
    sxy_edge = torch.as_tensor(sxy_edge, dtype=torch.float64).cpu()
    if sxy_edge.ndim == 2:
        if sxy_edge.shape[1] != 3:
            raise ValueError('stress block must have 3 columns (sx, sy, sxy)')
        sxy_edge = sxy_edge[:, 2]   # shear only; never integrate all three components
    elif sxy_edge.ndim != 1:
        raise ValueError('sxy_edge must be 1-D (shear) or (n, 3) (stress block)')
    order = torch.argsort(coords[:, 1])
    return edge_quadrature(coords[order, 1], sxy_edge[order], method) * thickness


def evaluate_replica(model, cases, noise_channel='noise_0pct', quadrature='simpson'):
    """Field relative L2 (Eq. 20) pooled over cases + applied-load recovery by boundary
    traction integration over the COMPLETE loaded edge (Eq. 6). Returns dict with
    per-case and pooled values."""
    disp_err = disp_truth = stress_err = stress_truth = 0.0
    per_case = []
    recovery = []
    for case in cases:
        chan = case.get(noise_channel, case['sensor_strain'])
        s = torch.as_tensor(chan, dtype=model.field_min.dtype, device=model.field_min.device)
        fc = torch.as_tensor(case['field_coords'], device=s.device, dtype=s.dtype)
        pred = model(fc, s).detach()
        truth = torch.as_tensor(case['field_targets'], device=s.device, dtype=s.dtype)
        d = (pred[:, :2] - truth[:, :2]).square().sum()
        t = truth[:, :2].square().sum()
        st = (pred[:, 2:] - truth[:, 2:]).square().sum()
        stt = truth[:, 2:].square().sum()
        disp_err += float(d); disp_truth += float(t)
        stress_err += float(st); stress_truth += float(stt)
        per_case.append((case['name'], (d / t).sqrt().item(), (st / stt).sqrt().item()))
        # load recovery over the complete loaded edge (x == L), corners included
        coords = torch.as_tensor(case['field_coords'], dtype=torch.float64)
        tol = 1e-9 * case['L']
        right = (coords[:, 0] - case['L']).abs() < tol
        edge_coords = coords[right]
        stress = model(edge_coords.to(s.dtype), s)[:, 2:].detach().double()
        f_pred = load_recovery_from_stress(edge_coords, stress, case['t'], quadrature)
        # the applied tip load acts in -y, so the signed edge-traction resultant is -P;
        # comparing against +P would double every error (sign convention, not physics)
        f_true = -float(case['P'])
        recovery.append((case['name'], f_pred, f_true, abs(f_pred - f_true) / abs(f_true)))
    pooled = {'disp': (disp_err / disp_truth) ** 0.5,
              'stress': (stress_err / stress_truth) ** 0.5}
    return {'pooled': pooled, 'per_case': per_case, 'load_recovery': recovery}


if __name__ == '__main__':
    torch.manual_seed(0)
    model = PaperReplicaModel()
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
            field_coords=torch.tensor([[0.1, 0.0], [0.7, 0.01], [1.0, -0.05], [1.0, 0.0], [1.0, 0.05]]),
            field_targets=torch.randn(5, 5) * 1e-3,
            P=100.0, t=0.01, L=1.0, H=0.1,
        ))
    model.fit_normalization(torch.stack([c['sensor_strain'] for c in cases]),
                            torch.stack([c['field_targets'] for c in cases]))
    model.prepare(cases)
    assert all(p.requires_grad for p in model.lam_params())
    hist = train_paper_replica(model, cases, device='cpu', epochs=5, adam_target=1e-9,
                               lbfgs_max_iter=3, log_every=0, verbose=False)
    assert len(hist['history']) == 5 and not hist['adam_converged']
    assert hist['gate'] == 'cap_reached'
    model.freeze_lambdas()
    res = evaluate_replica(model, cases)
    assert set(res['pooled']) == {'disp', 'stress'} and len(res['load_recovery']) == 2
    model.save('/tmp/paper_replica_selftest.pt')
    back = PaperReplicaModel.load('/tmp/paper_replica_selftest.pt')
    assert torch.equal(back.lambdas['grad'].detach(), model.lambdas['grad'].detach())
    print('PAPER-REPLICA SELFTEST OK')