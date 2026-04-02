# Project Context

## Overview
**LaSSI** (Large-Scale Structure Information) is a Fisher forecasting code for LSST and CMB lensing cross-correlation analyses (Schaan, Ferraro & Seljak 2021, arXiv:2007.12795). It computes auto- and cross-correlations of galaxy number density (g), galaxy shear (s), and CMB lensing convergence (k) — the 3x2pt and 6x2pt analyses.

This project is being extended to support the **mnu investigation**: understanding what constrains the neutrino mass sum and how dark energy assumptions affect those constraints. It inherits significant context from the `mnu_de` project (Cobaya MCMC chains with DESI DR2 BAO, Planck CMB, ACT lensing).

## Connection to mnu_de
The `mnu_de` project (at `/home/jiaqu/mnu_de/`) performs MCMC parameter estimation with real data. LaSSI complements this with **Fisher forecasts** — analytic predictions of parameter constraints from future/idealized surveys. Key shared science questions:
- How tightly can mnu be constrained from CMB lensing (2pt vs 4pt)?
- How much does dark energy (w0, wa) degrade mnu constraints?
- What is the "DE-free" neutrino mass bound?
- Role of BAO (standard vs differenced) in breaking degeneracies

## Codebase Structure (16K lines, 15 Python files)

### Core modules

| File | Lines | Purpose |
|------|-------|---------|
| `headers.py` | 104 | Central import hub — all dependencies, matplotlib settings |
| `utils.py` | 246 | Math utilities (Fourier transforms, binning, SVD matrix inversion) |
| `universe.py` | 1,012 | Cosmology via classylss: distances, H(z), P(k,z). Classes: `UnivNuWCurv`, `Projection`, `WeightTracer*` |
| `projection_kernel.py` | 1,502 | Lensing/galaxy projection kernels. Classes: `WeightTracerLSSTGold`, `WeightTracerLSSTSourcesDESCSRDV1` |
| `parameters_fisher.py` | 1,087 | Parameter spaces. Classes: `CosmoParams`, `GalaxyBiasParams`, `ShearMultBiasParams`, `PhotoZParams`, `PlanckPrior` |
| `cmb.py` | 1,072 | CMB experiment specs (beam, noise, foregrounds). Class: `CMB` |
| `cmb_lensing_rec.py` | 2,396 | CMB lensing reconstruction noise (quadratic estimator). Class: `CMBLensRec`. Uses vegas MC integration |
| `fisher_lsst.py` | 6,303 | Main Fisher engine. Class: `FisherLsst` — assembles data vector, covariance, derivatives, Fisher matrix |
| `mycorner.py` | 636 | Modified corner plot (from Dan Foreman-Mackey) for contour visualization |
| `colormaps.py` | 1,066 | Custom colormaps (viridis, plasma, etc.) — obsolete in modern matplotlib |

### Driver scripts
- `driver_fisher_lsst.py` (192 lines) — Main forecast (LSST 3x2pt + CMB S4 lensing)
- `driver_debug_fisher_lsst.py` (131 lines) — Debug version with reduced bins
- `driver_derivative_convergence_fisher_lsst.py` (372 lines) — Tests derivative convergence
- `driver_lensing_kernel_nulling.py` (37 lines) — Lensing kernel nulling

### Default configuration (paper Fig. 4)
- 10 tomographic bins, 50 ell bins, fsky = 0.35
- ell range: 20 to 1000 (conservative)
- CMB S4: 1 arcmin beam, 1 uK-arcmin noise
- Parameters: LCDM + mnu + w0 + wa + Omega_k, with Planck prior
- Magnification bias included
- Nuisance: 10 galaxy biases + 10 shear biases + 20 Gaussian photo-z + 90 outlier photo-z = 130 nuisance params

## Pipeline Flow
```
driver → CosmoParams, GalaxyBiasParams, ShearMultBiasParams, PhotoZParams
       → CMB(beam, noise) → CMBLensRec(cmb) → fNk (lensing noise)
       → FisherLsst(cosmoPar, ..., fNk)
           → Universe (classylss) → P(k,z), distances
           → Projection kernels → C_ell for all 2pt functions
           → Covariance matrix (Gaussian)
           → Numerical derivatives dC_ell/dparam
           → Fisher matrix F_ij = (dD/dp_i)^T Cov^{-1} (dD/dp_j)
           → Add Planck prior
           → Invert → parameter constraints
       → plotCosmoContours() via mycorner.py
```

## Python 2 → 3 Modernization (in progress)

### Issues identified (total ~335 changes needed):
| Issue | Count | Severity | Key files |
|-------|-------|----------|-----------|
| `print` statements | 262 | HIGH | All .py files |
| `reload()` builtin | 20 | HIGH | All driver/main files |
| `<>` operator | 9 | HIGH | fisher_lsst.py, parameters_fisher.py |
| `map()` returning list | 18+ | MEDIUM | universe.py, projection_kernel.py, cmb_lensing_rec.py |
| `__func__` state on methods | 44 | HIGH | cmb_lensing_rec.py |
| Integer division `/` vs `//` | TBD | LOW | Review all divisions |

### Modernization strategy
- Phase 1: Infrastructure (headers.py, utils.py, colormaps.py) — DONE
- Phase 2: Science modules (universe.py, projection_kernel.py, parameters_fisher.py, cmb.py, cmb_lensing_rec.py) — DONE
- Phase 3: Fisher engine (fisher_lsst.py — largest file) — DONE
- Phase 4: Drivers + reproduction of Fig. 4

## Data I/O
- **Input**: relative paths `./input/` (CAMB Cls, foreground templates, Planck Fisher prior)
- **Output**: `./output/{cov,dDatadPar,fisher}/` for cached intermediate results
- **Figures**: `./figures/`
- CMB lensing reconstruction caches in `./output/cmblensrec/`

## Dependencies
- `classylss` — CLASS Boltzmann code wrapper (cosmology backend)
- `pathos` — multiprocessing (parallel derivatives)
- `vegas` — adaptive Monte Carlo integration (CMB lensing noise)
- `numpy`, `scipy`, `matplotlib`, `astropy`

## HPC Environment
```bash
export DISABLE_MPI=false
module load StdEnv/2023
module load aocl-lapack/5.1
module load openblas
module load gsl
module load openmpi
module load fftw
module load cfitsio
module load python
source /home/jiaqu/.bashrc
```

## Decisions & Notes
- Fisher formalism complements MCMC results from mnu_de
- The 2pt vs 4pt lensing information decomposition (studied in mnu_de Session 12) can be computed analytically here
- `colormaps.py` can be dropped — viridis/plasma are built into modern matplotlib
- The `__func__` pattern in cmb_lensing_rec.py has been refactored to `self._integ_METHOD` instance attributes (Python 3 compatible)
