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

## Chain-derived Planck prior (Fig. 7 reproduction variant)

We can swap the LaSSI CAMB-based Planck Fisher (`Fisher_Planck_CAMB_withAlens.txt`) for a Fisher derived from Cobaya MCMC chains in the `mnu_de` project. Rationale: the chains use Planck NPIPE CamSpec + low-ell + EE_sroll2 with proper foregrounds/nuisance marginalisation, which is stronger than LaSSI's stylised 6-channel Gaussian-beam noise model — particularly for tau (sroll2).

### Chain sources (at `/scratch/jiaqu/chains/`)
| Chain | Model | Use for |
|-------|-------|---------|
| `mnu_cmb_only` | LCDM + mnu | LCDM Planck prior, A_L fixed |
| `mnude_cmb_only` | LCDM + mnu + w0wa | w0wa Planck prior, A_L fixed |
| `cmb_mnu_Alens` | LCDM + mnu + A_L | LCDM Planck prior, A_L sampled |
| `cmb_mnude_Alens` | LCDM + mnu + w0wa + A_L | w0wa Planck prior, A_L sampled |

All four are Planck-only (no lensing, no BAO). TTTEEE high-ell = NPIPE CamSpec; low-ell TT = Planck 2018; low-ell EE = sroll2. R-1 < 0.013.

### Parameter basis conversion
Chains sample `{ombh2, omch2, cosmomc_theta, logA, ns, tau, mnu, [w, wa], [Alens]}`. LaSSI uses `{Omega_cdm, Omega_b, A_s_ratio, n_s, h, tau_reio, m_nu, w_0, w_a, Omega_k, [A_L]}`. Conversion:
- `Omega_cdm = omch2 / h^2`, `Omega_b = ombh2 / h^2`, `h = H0/100`, `A_s_ratio = As / 2.105e-9`
- H0 and As are chain-derived parameters
- Omega_k not sampled in these chains → embedded with huge diagonal (1e12), effectively fixed at 0

### Scripts
- `scripts/compute_planck_fisher_from_chains.py` — loads getdist chains, computes covariance in LaSSI basis, inverts to Fisher, saves to `Fisher_Planck_chain_chain_{lcdm,w0wa}_mnu[_Alens].txt` in `$LASSI_FISHER_OUT`.
- `scripts/fig7_from_chains.py` — 1x3 bar plot comparing CAMB prior, chain prior (A_L fixed), and chain prior (A_L marginalised). Reads `$LSST_FISHER_SUFFIX` env var to switch between LSST Fisher caches (default mnu_fid=0.1001, or `mnu060`). Output: `fig7_from_chains[_SUFFIX].pdf`.

### Key finding (2026-04-24)
Chain prior gives substantially *smaller* R than CAMB prior in the paper's LSST Fisher at mnu_fid=0.1001:

| Prior | 3x2pt R | 6x2pt R |
|-------|---------|---------|
| CAMB Fisher (A_L fix) | 2.37 | 1.70 |
| Chain `mnude_cmb_only` (A_L fix) | 1.42 | 1.15 |
| Chain `cmb_mnude_Alens` (A_L marg) | 1.52 | 1.20 |

30%+ shift. Direction is consistent with the chain carrying more real Planck information (proper tau from sroll2, real data likelihoods). Secondary contributors: mnu wall effects in chain covariance.

### mnu_fid consistency — RESOLVED (2026-04-24)
LaSSI's default LSST Fisher is at mnu_fid = 0.1001 eV (normal hierarchy); chains are at mnu_fid ~ 0.06 eV (NPIPE). To test whether this linearisation mismatch was driving the CAMB-vs-chain R discrepancy, `CosmoParams` was extended with `mnuFid` and `hierarchy` kwargs:

```python
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, mnuFid=0.06, hierarchy='degenerate')
```

`hierarchy='degenerate'` (equal masses) is required at mnu=0.06 because normal hierarchy has a physical minimum ~0.058 eV and the derivative low point (0.04 eV) falls below it. `computeNuMasses(normal=False)` now returns `mSum/3` per species (was inverted hierarchy).

**mnu060 LSST Fisher regenerated** (job 1401161, 14.3 min on 64 CPUs). R comparison:

| Prior | Dataset | R (mν=0.1001) | R (mν=0.06) | Δ |
|---|---|---|---|---|
| CAMB_afix | 3×2pt | 2.37 | 2.25 | −0.12 |
| chain_afix | 3×2pt | 1.42 | 1.43 | +0.01 |
| chain_Alens_marg | 3×2pt | 1.52 | 1.52 | 0.00 |
| CAMB_afix | 6×2pt | 1.70 | 1.70 | 0.00 |
| chain_afix | 6×2pt | 1.15 | 1.16 | +0.01 |
| chain_Alens_marg | 6×2pt | 1.20 | 1.22 | +0.02 |

**Conclusion**: mnu_fid mismatch contributes ≤ 0.12 to R — negligible. The 30%+ CAMB↔chain shift is real and dominated by genuine information content differences (foreground modeling, τ from EE_sroll2).

### Reproduction commands
```bash
cd /home/jiaqu/LaSSI

# Step 1: chain-derived Planck Fishers (cheap, <1 min)
python scripts/compute_planck_fisher_from_chains.py

# Step 2a (default, uses existing LSST cache at mnu_fid=0.1001):
python scripts/fig7_from_chains.py

# Step 2b (regenerate LSST cache at mnu_fid=0.06; heavier). Two paths:
#
# SLURM batch (~15 min on 64 CPU): writes to scratch.
sbatch scripts/sbatch_lsst_fisher_mnu060.sh

# NOTE: compute/debug nodes cannot write $HOME. After the job finishes,
# manually publish the caches from the login node:
cp /scratch/jiaqu/lassi_mnu060/output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_*.txt \
   /home/jiaqu/LaSSI/output/fisher/

# Or debug node path (same machinery):
#   srun -n 1 -u bash scripts/run_driver_mnu060.sh

# Step 2c: rerun the bar plot with the new cache.
LSST_FISHER_SUFFIX=mnu060 python scripts/fig7_from_chains.py
```

Outputs under `$LASSI_FISHER_OUT` (default `/scratch/jiaqu/lassi_fisher`):
- `Fisher_Planck_chain_chain_{lcdm,w0wa}_mnu[_Alens].txt`
- `fig7_from_chains.pdf` (mnu_fid=0.1001)
- `fig7_from_chains_mnu060.pdf` (mnu_fid=0.06, after driver_fisher_lsst_mnu060.py completes)
- `output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_{gs,gks}.txt`
