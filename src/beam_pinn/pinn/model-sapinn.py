"""Per-point self-adaptive weights for the beam PINN (McClenny & Tagliagosto, 2020).

Each squared residual is multiplied by its learnable pointwise mask lambda**2.
Call ``prepare(cases)`` before constructing an optimizer so these parameters are
included. Loss evaluation also registers missing masks lazily as a safety net.
The installed base Model and its default behavior remain untouched.
"""

import torch
from torch import nn
from beam_pinn.pinn.model import Model


class PerPointSAPinn(Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config['per_point_sa_pinn'] = True
        self.lambdas = nn.ParameterDict()
        self._lambda_cases = set()

    def prepare(self, cases):
        for case in cases:
            name = case['name']
            shapes = {
                'equilibrium': (len(case['collocation_coords']), 2),
                'constitutive': (len(case['collocation_coords']), 3),
                'dirichlet': (len(case['clamp_coords']), 2),
                'neumann': (len(case['traction_coords']), 2),
                'sensor': (self.num_sensors, 3),
                'field': (len(case['field_coords']), 5),
            }
            for component, shape in shapes.items():
                key = f'{name}|{component}'
                if key not in self.lambdas:
                    self.lambdas[key] = nn.Parameter(torch.ones(shape, dtype=self.sensor_min.dtype, device=self.sensor_min.device))
            self._lambda_cases.add(name)
        return self

    def calculate_losses(self, cases, loss_weights=None):
        if any(case['name'] not in self._lambda_cases for case in cases):
            self.prepare(cases)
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
        totals = {k: [] for k in names}; field_squared_error = None; field_node_count = 0
        G = self.E / (2 * (1 + self.nu)); C = self.E / (1 - self.nu**2)
        for case in cases:
            s = torch.as_tensor(case['sensor_strain'], dtype=self.sensor_min.dtype, device=self.sensor_min.device)
            c = torch.as_tensor(case['collocation_coords'], dtype=s.dtype, device=s.device).detach().clone().requires_grad_(True)
            def grad(v, coords): return torch.autograd.grad(v.sum(), coords, create_graph=True, retain_graph=True)[0]
            if 'field_coords' not in case or 'field_targets' not in case:
                raise ValueError("each case must include 'field_coords' and 'field_targets'")
            fc = torch.as_tensor(case['field_coords'], dtype=s.dtype, device=s.device)
            ft = torch.as_tensor(case['field_targets'], dtype=s.dtype, device=s.device)
            fp = self(fc, s); fs = fp.new_tensor([self.u_ref, self.u_ref, self.sigma_ref, self.sigma_ref, self.sigma_ref])
            fe = ((fp-ft)/fs).square() / torch.maximum(ft[:,:2].abs().amax()/self.u_ref, ft[:,2:].abs().amax()/self.sigma_ref).clamp_min(1e-8).square()
            field_squared_error = (fe*self.lambdas[f"{case['name']}|field"].square()).sum() if field_squared_error is None else field_squared_error + (fe*self.lambdas[f"{case['name']}|field"].square()).sum()
            field_node_count += ft.shape[0]
            out=self(c,s); ux,uy,sx,sy,txy=out.unbind(-1); gux,guy=grad(ux,c),grad(uy,c); ex,ey,exy=self.strain_from_gradients(gux,guy); gsx,gsy,gt=grad(sx,c),grad(sy,c),grad(txy,c)
            eq=torch.stack(((gsx[:,0]+gt[:,1])/(self.sigma_ref/self.L),(gt[:,0]+gsy[:,1])/(self.sigma_ref/self.L)),-1)
            co=torch.stack(((sx-C*(ex+self.nu*ey))/self.sigma_ref,(sy-C*(ey+self.nu*ex))/self.sigma_ref,(txy-2*G*exy)/self.sigma_ref),-1)
            key=case['name']+'|'
            totals['equilibrium'].append((eq.square()*self.lambdas[key+'equilibrium'].square()).mean())
            totals['constitutive'].append((co.square()*self.lambdas[key+'constitutive'].square()).mean())
            d=self(torch.as_tensor(case['clamp_coords'],device=s.device,dtype=s.dtype),s); totals['dirichlet'].append(((d[:,:2]/self.u_ref).square()*self.lambdas[key+'dirichlet'].square()).mean())
            tc=torch.as_tensor(case['traction_coords'],device=s.device,dtype=s.dtype); tr=self(tc,s)[:,2:]; n=torch.as_tensor(case['traction_normals'],device=s.device,dtype=s.dtype); target=torch.as_tensor(case['traction_targets'],device=s.device,dtype=s.dtype)
            pred=torch.stack((tr[:,0]*n[:,0]+tr[:,2]*n[:,1],tr[:,2]*n[:,0]+tr[:,1]*n[:,1]),-1)
            totals['neumann'].append((((pred-target)/self.sigma_ref).square()*self.lambdas[key+'neumann'].square()).mean())
            sc=torch.as_tensor(case['sensor_coords'],device=s.device,dtype=s.dtype).detach().clone().requires_grad_(True); ss=self(sc,s); a,b=grad(ss[:,0],sc),grad(ss[:,1],sc); strain=torch.stack(self.strain_from_gradients(a,b),-1)
            totals['sensor'].append((((strain-s)/self.eps_ref).square()*self.lambdas[key+'sensor'].square()).mean())
        if not cases or any(not totals[k] for k in names if k!='field'): raise ValueError('cases must not be empty')
        components={k:torch.stack(v).mean() for k,v in totals.items() if k!='field'}; components['field']=field_squared_error/field_node_count
        components['total']=sum(weights[k]*components[k] for k in names)
        return components['total'], {'total':components['total'],**components}

    def weight_report(self):
        return {c: float(torch.stack([p.detach().square().mean() for k,p in self.lambdas.items() if k.endswith('|'+c)]).mean()) for c in self.loss_names}

    @classmethod
    def from_checkpoint(cls, path, map_location=None):
        ck=torch.load(path,map_location=map_location,weights_only=False)
        model=cls(**{k:v for k,v in ck['config'].items() if k!='per_point_sa_pinn'})
        state=ck['state_dict'];
        for key,value in state.items():
            if key.startswith('lambdas.'):
                pname=key[len('lambdas.'):]
                model.lambdas[pname]=nn.Parameter(torch.ones_like(value))
                model._lambda_cases.add(pname.rsplit('|',1)[0])
        model.load_state_dict(state)
        return model.to(map_location) if map_location is not None else model


if __name__ == '__main__':
    import numpy as np
    torch.manual_seed(7)
    def case(name):
        return dict(name=name,sensor_strain=torch.zeros(3,3),collocation_coords=torch.tensor([[.2,0.],[.5,.01]]),clamp_coords=torch.tensor([[0.,0.],[0.,.02]]),traction_coords=torch.tensor([[1.,0.],[1.,.02]]),traction_normals=torch.tensor([[1.,0.],[1.,0.]]),traction_targets=torch.zeros(2,2),sensor_coords=torch.tensor([[.2,0.],[.5,.01],[.8,0.]]),field_coords=torch.tensor([[.1,0.],[.7,.01]]),field_targets=torch.zeros(2,5))
    cases=[case('a'),case('b')]
    model=PerPointSAPinn(hidden_layers=1,width=8); base=Model(hidden_layers=1,width=8); base.load_state_dict(model.state_dict(),strict=False)
    model.prepare(cases)
    l,_=model.calculate_losses(cases); b,_=base.calculate_losses(cases)
    torch.testing.assert_close(l,b,rtol=1e-12,atol=1e-12)
    opt=torch.optim.Adam(list(model.parameters())+list(base.parameters()),lr=1e-3)
    before=[p.detach().clone() for p in model.lambdas.values()]; opt.zero_grad(); l,_=model.calculate_losses(cases); l.backward(); opt.step()
    assert any(not torch.equal(x,p) for x,p in zip(before,model.lambdas.values()))
    after,_=model.calculate_losses(cases); assert not torch.isclose(after,l)
    report=model.weight_report(); assert len(report)==6 and all(isinstance(v,float) and v>0 for v in report.values())
    print('MODEL-SAPINN SELFTEST OK')
