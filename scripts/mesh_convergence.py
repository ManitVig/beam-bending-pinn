"""Reproducible CPS8 mesh refinement and aspect-ratio study."""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beam_pinn.analytics.beam import rel_l2, sigma_xx_exact, tip_deflection_eb, tip_deflection_tim, u_y_exact
from beam_pinn.fea.deck import CantileverConfig, build_mesh, write_inp
from beam_pinn.fea.runner import find_ccx, run_ccx

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs'/'mesh_convergence'
CASES=[(20,2),(40,4),(60,6),(80,8),(100,10),(100,5),(50,10)]

def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[]
 print('ccx:',find_ccx())
 for nx,ny in CASES:
  cfg=CantileverConfig(L=1.,H=.1,t=.01,E=70e9,nu=.30,P=1000.,nx=nx,ny=ny,element='CPS8')
  name=f'mesh_{nx}x{ny}'; d=OUT/name; inp=write_inp(cfg,d/f'{name}.inp')
  coords,elements,_,_=build_mesh(cfg)
  # CPS8 corner nodes are first four in counter-clockwise order.
  q=coords[elements[:,:4]-1]; area=.5*np.sum(q[:,:,0]*np.roll(q[:,:,1],-1,axis=1)-q[:,:,1]*np.roll(q[:,:,0],-1,axis=1),axis=1)
  if not np.all(np.isfinite(coords)) or np.any(area<=0): raise ValueError(f'{name}: invalid coordinates or non-positive element orientation/area')
  hx_over_hy=float((cfg.L/nx)/(cfg.H/ny)); aspect=max(hx_over_hy,1.0/hx_over_hy)
  res=run_ccx(inp); x,y=res.coords.T
  tip=np.isclose(x,cfg.L)&np.isclose(y,0.)
  if tip.sum()!=1: raise ValueError(f'{name}: missing unique neutral-axis tip node')
  uy=float(res.disp[tip,1][0]); eb=-tip_deflection_eb(cfg.P,cfg.L,cfg.E,cfg.I); tim=-tip_deflection_tim(cfg.P,cfg.L,cfg.E,cfg.I,cfg.G,cfg.A)
  na=np.isclose(y,0.)&(x>=2*cfg.H); fib=((np.isclose(y,cfg.H/2))|(np.isclose(y,-cfg.H/2)))&(x>=2*cfg.H)
  if not na.any() or not fib.any(): raise ValueError(f'{name}: missing comparison samples')
  eu=rel_l2(res.disp[na,1],u_y_exact(x[na],cfg.P,cfg.L,cfg.E,cfg.I)); es=rel_l2(res.stress[fib,0],sigma_xx_exact(x[fib],y[fib],cfg.P,cfg.L,cfg.I))
  clamp=np.isclose(x,0.)
  if not clamp.any(): raise ValueError(f'{name}: missing clamp nodes')
  clamp_sxx_peak_mpa=float(np.max(np.abs(res.stress[clamp,0]))*1e-6)
  vals=[uy,eu,es,hx_over_hy,aspect,clamp_sxx_peak_mpa]
  if not np.all(np.isfinite(vals)): raise ValueError(f'{name}: invalid result metrics')
  row=dict(nx=nx,ny=ny,elements=len(elements),nodes=len(coords),hx_over_hy=hx_over_hy,aspect_ratio=aspect,min_area_m2=float(area.min()),positive_area=bool(np.all(area>0)),tip_uy_m=uy,tip_eb_error_pct=abs(uy-eb)/abs(eb)*100,tip_tim_error_pct=abs(uy-tim)/abs(tim)*100,na_uy_rel_l2_pct=eu*100,fibre_sxx_rel_l2_pct=es*100,clamp_sxx_peak_mpa=clamp_sxx_peak_mpa)
  rows.append(row); print(row)
 with (OUT/'results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8,5))
 for metric,label in [('tip_tim_error_pct','Tip vs Timoshenko'),('na_uy_rel_l2_pct','Neutral-axis uy'),('fibre_sxx_rel_l2_pct','Fibre sxx')]: ax.plot([r['elements'] for r in rows[:5]],[r[metric] for r in rows[:5]],'o-',label=label)
 ax.set(xscale='log',yscale='log',xlabel='CPS8 element count',ylabel='Relative error (%)');ax.grid(True,which='both',alpha=.3);ax.legend();fig.tight_layout();fig.savefig(OUT/'convergence.png',dpi=160)
 return 0
if __name__=='__main__': raise SystemExit(main())
