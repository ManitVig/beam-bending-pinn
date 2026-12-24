# Phase 1: Mesh convergence and beam-theory validation

## Setup and methods

A 2D plane-stress cantilever was solved with quadratic CPS8 elements. The setup uses
`L = 1.0 m`, `H = 0.1 m`, thickness `0.01 m`, `E = 70 GPa`, `ν = 0.30`, and a
`1000 N` downward tip load. Seven structured meshes were studied. The recorded metrics
are taken directly from `runs/mesh_convergence/results.csv`; the convergence plot is
`runs/mesh_convergence/convergence.png`.

Tip vertical displacement is compared with Euler–Bernoulli (EB) and Timoshenko beam
theory. Relative L₂ displacement error is evaluated on neutral-axis nodes and relative
L₂ `sxx` error on the top and bottom fibres, in the region `x ≥ 2H = 0.2 m` to exclude
the clamp-local disturbance. The error percentages below are those reported by the
study. Mesh quality checks require finite coordinates and positive signed area for
every element; `hx_over_hy = (L/nx)/(H/ny)` and `aspect_ratio = max(hx_over_hy,
1/hx_over_hy)`.

## Mesh sanity and results

All seven meshes have positive element area/orientation (`positive_area=True`). The
smallest tested mesh, 20×2 (165 nodes), passes the smoke limits: its neutral-axis
and fibre relative L₂ errors are 0.4543146825% and 0.2003429811%, respectively, and
tip error is below 0.4% against both beam theories. The 80×8 mesh has 640 CPS8
elements and 2,097 nodes and is recommended as the practical production mesh for
spatial sampling.

| nx×ny | Elements | Nodes | hx_over_hy | aspect_ratio | min area (m²) | tip uy (m) | tip EB error (%) | tip Timoshenko error (%) | neutral-axis uy L₂ (%) | fibre sxx L₂ (%) | clamp peak sxx (MPa) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20×2 | 40 | 165 | 1.0 | 1.0 | 0.0024999999999896303 | -0.00573672 | 0.39260000000002776 | 0.38440166699739226 | 0.4543146825348041 | 0.20034298110513427 | 61.542699999999996 |
| 40×4 | 160 | 569 | 1.0 | 1.0 | 0.0006249999999966161 | -0.00574341 | 0.5096750000000307 | 0.2682327842825649 | 0.5956741261384632 | 0.4125950953501818 | 66.4092 |
| 60×6 | 360 | 1,213 | 1.0 | 1.0 | 0.00027777777777616454 | -0.00574482 | 0.534350000000036 | 0.24374875967450257 | 0.62586418551168 | 0.5211204377731818 | 70.4837 |
| 80×8 | 640 | 2,097 | 1.0 | 1.0 | 0.0001562499999990634 | -0.00574542 | 0.5448500000000344 | 0.23333002579873519 | 0.6387281910303406 | 0.5821867083270211 | 74.17179999999999 |
| 100×10 | 1,000 | 3,221 | 1.0 | 1.0 | 9.999999999938877e-05 | -0.00574574 | 0.5504500000000314 | 0.22777336773166126 | 0.6457291405473118 | 0.6189561571755097 | 77.5013 |
| 100×5 | 500 | 1,711 | 0.5 | 2.0 | 0.00019999999999885474 | -0.00574524 | 0.5417000000000379 | 0.2364556459614624 | 0.6343562566395377 | 0.5025659192202684 | 71.23129999999999 |
| 50×10 | 500 | 1,621 | 2.0 | 2.0 | 0.0001999999999987949 | -0.00574504 | 0.5382000000000283 | 0.23992855725339488 | 0.6301793917158774 | 0.5630496435623833 | 73.0359 |

## Comparison region and error budget

The recommended 80×8 mesh passes the smoke acceptance gates below. Field metrics
use the comparison mask `x ≥ 2H` (`x ≥ 0.2 m`).

| Metric | Acceptance threshold | 80×8 observed | Result |
|---|---:|---:|---|
| Tip displacement vs Timoshenko | <3% | 0.23333002579873519% | Pass |
| Neutral-axis `uy` relative L₂ (`x ≥ 2H`) | <2% | 0.6387281910303406% | Pass |
| Fibre `sxx` relative L₂ (`x ≥ 2H`) | <5% | 0.5821867083270211% | Pass |

For the recommended 80×8 mesh, tip displacement is `-0.00574542 m`; its reported
absolute relative errors are 0.5448500000% vs EB and 0.2333300258% vs Timoshenko.
In the `x ≥ 0.2 m` region, neutral-axis displacement relative L₂ error is
0.6387281910% and fibre `sxx` relative L₂ error is 0.5821867083%. Thus the reported
beam-theory and spatial field discrepancies are each below 1% for the recommendation.

Across the isotropic refinement family (20×2 through 100×10), tip error relative to
Timoshenko decreases from 0.3844016670% to 0.2277733677%. Neutral-axis displacement
and fibre stress errors rise slightly, from 0.4543146825% to 0.6457291405% and from
0.2003429811% to 0.6189561572%, respectively, while remaining below 1%. Therefore the
results do not show monotone convergence for every metric, and no such claim is made.

The equal-element comparison is 100×5 versus 50×10 (500 elements each). The former
has `hx_over_hy=0.5`, `aspect_ratio=2.0`, tip Timoshenko error 0.2364556459614624%,
neutral-axis error 0.6343562566395377%, and fibre error 0.5025659192202684%. The latter
has `hx_over_hy=2.0`, `aspect_ratio=2.0`, and corresponding errors 0.23992855725339488%,
0.6301793917158774%, and 0.5630496435623833%. Their sampled metrics are similar, with
differences in fibre error; equal element count and aspect ratio alone do not make the
meshes identical in directional sampling.

Clamp peak `sxx` is included only as a diagnostic. It rises from 61.5427 MPa to
77.5013 MPa across the isotropic family. This clamp-local peak is not a validated
strength prediction or a mesh-independent quantity; clamp-local stresses remain
outside the validated scope.

## Recommendation

Use 80×8 (640 CPS8 elements, 2,097 nodes) as the practical production mesh for spatial
sampling. It resolves the field with sub-1% reported errors in the stated comparison
region at a moderate node count. The 20×2 mesh is sufficient for the smoke check, but
its much smaller node count limits spatial sampling density.
