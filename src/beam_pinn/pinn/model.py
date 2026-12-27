import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, num_sensors=3, hidden_layers=6, width=30, E=70e9, nu=.30,
                 L=1., H=.1, t=.01, P_ref=100., trainable_weights=False, positional_encoding=False):
        super().__init__()
        self.config = dict(num_sensors=num_sensors, hidden_layers=hidden_layers, width=width,
                           E=E, nu=nu, L=L, H=H, t=t, P_ref=P_ref, trainable_weights=trainable_weights,
                           positional_encoding=positional_encoding)
        self.trainable_weights = trainable_weights
        self.positional_encoding = positional_encoding
        if positional_encoding:
            self.register_buffer('pe_freqs', torch.tensor([2.0 ** k for k in range(8)]))
        self.loss_names = ('equilibrium', 'constitutive', 'dirichlet', 'neumann', 'sensor', 'field')
        if trainable_weights:
            self.log_weights = nn.Parameter(torch.zeros(6))
        self.num_sensors, self.E, self.nu = num_sensors, E, nu
        self.L, self.H, self.t = L, H, t
        I = t * H**3 / 12
        self.u_ref = P_ref * L**3 / (3 * E * I)
        self.eps_ref = P_ref * L * H / (2 * E * I)
        self.sigma_ref = E * self.eps_ref
        self.register_buffer('sensor_min', torch.full((num_sensors, 3), -self.eps_ref))
        self.register_buffer('sensor_max', torch.full((num_sensors, 3), self.eps_ref))
        self.register_buffer('field_min', torch.tensor([-self.u_ref, -self.u_ref, -self.sigma_ref, -self.sigma_ref, -self.sigma_ref]))
        self.register_buffer('field_max', -self.field_min.clone())
        dims = [2 + (4 * len(self.pe_freqs) if positional_encoding else 0) + num_sensors * 3] + [width] * hidden_layers + [5]
        layers = []
        for a, b in zip(dims, dims[1:]):
            layers.append(nn.Linear(a, b))
            if b != 5: layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def fit_normalization(self, sensor_readings, field_targets):
        s = torch.as_tensor(sensor_readings, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        f = torch.as_tensor(field_targets, dtype=self.field_min.dtype, device=self.field_min.device)
        if s.numel() == 0 or s.shape[-2:] != (self.num_sensors, 3): raise ValueError('sensor_readings must end in (num_sensors, 3)')
        if f.numel() == 0 or f.shape[-1:] != (5,): raise ValueError('field_targets must end in 5 components')
        s = s.reshape(-1, self.num_sensors, 3); f = f.reshape(-1, 5)
        slo, shi = s.amin(0), s.amax(0); flo, fhi = f.amin(0), f.amax(0)
        self.sensor_min.copy_(slo); self.sensor_max.copy_(torch.where(shi > slo, shi, slo + 1))
        self.field_min.copy_(flo); self.field_max.copy_(torch.where(fhi > flo, fhi, flo + 1))
        return self

    @staticmethod
    def _scale(x, lo, hi): return 2 * (x - lo) / (hi - lo) - 1
    @staticmethod
    def _unscale(x, lo, hi): return lo + (x + 1) * (hi - lo) / 2

    def forward(self, coords, sensor_readings):
        c = torch.as_tensor(coords, dtype=self.sensor_min.dtype, device=self.sensor_min.device)
        shape = c.shape[:-1]; c = c.reshape(-1, 2)
        s = torch.as_tensor(sensor_readings, dtype=c.dtype, device=c.device).reshape(self.num_sensors, 3)
        sn = self._scale(s, self.sensor_min, self.sensor_max)
        sn = torch.where(self.sensor_max > self.sensor_min, sn, torch.zeros_like(sn)).reshape(1, -1).expand(len(c), -1)
        cn = self._scale(c, c.new_tensor([0., -self.H / 2]), c.new_tensor([self.L, self.H / 2]))
        if self.positional_encoding:
            enc = torch.cat(tuple(torch.sin(torch.pi * f * cn) for f in self.pe_freqs) +
                            tuple(torch.cos(torch.pi * f * cn) for f in self.pe_freqs), -1)
            features = torch.cat((cn, enc, sn), -1)
        else:
            features = torch.cat((cn, sn), -1)
        y = self._unscale(self.net(features), self.field_min, self.field_max)
        return y.reshape(*shape, 5)

    @staticmethod
    def strain_from_gradients(grad_ux, grad_uy):
        return grad_ux[..., 0], grad_uy[..., 1], .5 * (grad_ux[..., 1] + grad_uy[..., 0])

    def calculate_losses(self, cases, loss_weights=None):
        names = ('equilibrium', 'constitutive', 'dirichlet', 'neumann', 'sensor', 'field')
        if self.trainable_weights:
            if loss_weights:
                raise ValueError('loss_weights override not allowed with trainable weights')
            weights = dict(zip(names, torch.softmax(self.log_weights, dim=0) * 6))
        else:
            weights = dict.fromkeys(names, 1.)
            if loss_weights:
                unknown = set(loss_weights) - set(names)
                if unknown: raise ValueError(f'unknown loss weight keys: {sorted(unknown)}')
                weights.update(loss_weights)
        totals = {k: [] for k in names}; field_squared_error = None; field_node_count = 0; G = self.E / (2 * (1 + self.nu)); C = self.E / (1 - self.nu**2)
        for case in cases:
            s = torch.as_tensor(case['sensor_strain'], dtype=self.sensor_min.dtype, device=self.sensor_min.device)
            c = torch.as_tensor(case['collocation_coords'], dtype=s.dtype, device=s.device).detach().clone().requires_grad_(True)
            def grad(v, coords): return torch.autograd.grad(v.sum(), coords, create_graph=True, retain_graph=True)[0]
            if 'field_coords' not in case or 'field_targets' not in case:
                raise ValueError("each case must include 'field_coords' and 'field_targets'")
            field_coords = torch.as_tensor(case['field_coords'], dtype=s.dtype, device=s.device)
            field_targets = torch.as_tensor(case['field_targets'], dtype=s.dtype, device=s.device)
            field_prediction = self(field_coords, s)
            field_scale = field_prediction.new_tensor([self.u_ref, self.u_ref, self.sigma_ref, self.sigma_ref, self.sigma_ref])
            field_error = ((field_prediction - field_targets) / field_scale).square()
            case_scale = torch.maximum((field_targets[:, :2].abs().amax() / self.u_ref), (field_targets[:, 2:].abs().amax() / self.sigma_ref)).clamp_min(1e-8)
            field_error = field_error / case_scale.square()
            field_squared_error = field_error.sum() if field_squared_error is None else field_squared_error + field_error.sum()
            field_node_count += field_targets.shape[0]
            out = self(c, s); ux, uy, sx, sy, txy = out.unbind(-1)
            gux, guy = grad(ux, c), grad(uy, c); ex, ey, exy = self.strain_from_gradients(gux, guy)
            gsx, gsy, gt = grad(sx, c), grad(sy, c), grad(txy, c)
            eq = torch.stack(((gsx[:, 0] + gt[:, 1]) / (self.sigma_ref / self.L), (gt[:, 0] + gsy[:, 1]) / (self.sigma_ref / self.L)), -1)
            constitutive = torch.stack(((sx-C*(ex+self.nu*ey))/self.sigma_ref, (sy-C*(ey+self.nu*ex))/self.sigma_ref, (txy-2*G*exy)/self.sigma_ref), -1)
            totals['equilibrium'].append(eq.square().mean())
            totals['constitutive'].append(constitutive.square().mean())
            d = self(torch.as_tensor(case['clamp_coords'], device=s.device, dtype=s.dtype), s); totals['dirichlet'].append(((d[:,:2]/self.u_ref)**2).mean())
            tc = torch.as_tensor(case['traction_coords'], device=s.device, dtype=s.dtype); tr = self(tc, s)[:, 2:]
            n = torch.as_tensor(case['traction_normals'], device=s.device, dtype=s.dtype); target = torch.as_tensor(case['traction_targets'], device=s.device, dtype=s.dtype)
            pred = torch.stack((tr[:,0]*n[:,0]+tr[:,2]*n[:,1], tr[:,2]*n[:,0]+tr[:,1]*n[:,1]), -1)
            totals['neumann'].append((((pred-target)/self.sigma_ref)**2).mean())
            sc = torch.as_tensor(case['sensor_coords'], device=s.device, dtype=s.dtype).detach().clone().requires_grad_(True)
            ss = self(sc, s); a, b = grad(ss[:,0], sc), grad(ss[:,1], sc)
            strain = torch.stack(self.strain_from_gradients(a, b), -1)
            totals['sensor'].append((((strain-s)/self.eps_ref)**2).mean())
        if not cases or any(not totals[k] for k in names if k != 'field'): raise ValueError('cases must not be empty')
        components = {k: torch.stack(v).mean() for k, v in totals.items() if k != 'field'}
        components['field'] = field_squared_error / field_node_count
        components['total'] = sum(weights[k] * components[k] for k in names)
        return components['total'], {'total': components['total'], **components}

    def weight_report(self):
        if self.trainable_weights:
            weights = torch.softmax(self.log_weights.detach(), dim=0) * 6
            return {name: float(weights[i]) for i, name in enumerate(self.loss_names)}
        weights = dict.fromkeys(self.loss_names, 1.)
        return {name: float(weights[name]) for name in self.loss_names}

    def train_step(self, cases, optimizer, loss_weights=None):
        optimizer.zero_grad(); loss, parts = self.calculate_losses(cases, loss_weights); loss.backward(); optimizer.step()
        return {k: v.detach() for k, v in parts.items()}

    def save(self, path):
        from pathlib import Path
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': self.config, 'state_dict': self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location=None):
        ck = torch.load(path, map_location=map_location, weights_only=False); model = cls(**ck['config']); model.load_state_dict(ck['state_dict']); return model.to(map_location) if map_location is not None else model
