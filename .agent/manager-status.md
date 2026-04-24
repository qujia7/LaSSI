# Agent Manager Status

## Current State
- **Date**: 2026-04-24
- **Status**: Active — Session 2: chain-derived Planck Fisher drops into Fig. 7 reproduction. `CosmoParams` now accepts `mnuFid` and `hierarchy` kwargs; LSST Fisher regeneration at mnu_fid=0.06 submitted as SLURM job 1401161 (`sbatch_lsst_fisher_mnu060.sh`).

## Session 2 (2026-04-24) — Chain-derived Planck Fisher for Fig. 7

**Goal**: Replace LaSSI's stylised CAMB-based Planck Fisher (`Fisher_Planck_CAMB_withAlens.txt`, 6-channel Gaussian-beam model) with a Fisher derived from Cobaya MCMC chains from the `mnu_de` project (Planck NPIPE CamSpec + low-ell + sroll2).

**Chains consumed** (`/scratch/jiaqu/chains/`): `mnu_cmb_only`, `mnude_cmb_only`, `cmb_mnu_Alens`, `cmb_mnude_Alens`. All converged.

**Deliverables**:
- `scripts/compute_planck_fisher_from_chains.py` — getdist → LaSSI basis → invert → save.
- `scripts/fig7_from_chains.py` — 1x3 bar plot, reads `$LSST_FISHER_SUFFIX` to select LSST cache.
- `scripts/driver_fisher_lsst_mnu060.py` — regenerate LSST Fisher at mnu_fid=0.06, degenerate hierarchy, `name='mnu060'` cache suffix. Writes to CWD so it can be run from a scratch workdir.
- `scripts/run_driver_mnu060.sh` — debug-node shell wrapper (symlinks `./input`, creates scratch output dirs, invokes the driver).
- `scripts/sbatch_lsst_fisher_mnu060.sh` — SLURM batch version (64 CPU × 3h, `/scratch/jiaqu/lassi_mnu060`, copies the gs/gks Fisher files back to `output/fisher/` on success).
- `parameters_fisher.py` — added `mnuFid=0.1001` (kw, default preserves legacy) and `hierarchy='normal'` (kw) to `CosmoParams.__init__`. `computeNuMasses` now has a degenerate branch (equal masses) used when `hierarchy != 'normal'`.
- `.agent/project-context.md` — reproduction commands + parameter-basis table.

**Key finding**: chain prior shifts R (= σ(mν)_w0wa / σ(mν)_LCDM) by ~30% relative to the CAMB Fisher at mnu_fid=0.1001:

| Prior | 3x2pt R | 6x2pt R |
|-------|---------|---------|
| CAMB Fisher (A_L fixed) | 2.37 | 1.70 |
| Chain `mnude_cmb_only` (A_L fixed) | 1.42 | 1.15 |
| Chain `cmb_mnude_Alens` (A_L marg) | 1.52 | 1.20 |

Chain prior carries more real Planck info (sroll2 tau, foregrounds, CamSpec).

**Submitted**: `sbatch scripts/sbatch_lsst_fisher_mnu060.sh` → job 1401161 (pending 2026-04-24 01:40Z). On success the sbatch script copies `_mnu060_fisherdata_{gs,gks}.txt` back into `output/fisher/`. Then `LSST_FISHER_SUFFIX=mnu060 python scripts/fig7_from_chains.py` → `fig7_from_chains_mnu060.pdf`.

## Milestone: Reproduce Fig. 4 (w0waCDM baseline constraints)
Paper: Schaan, Ferraro & Seljak 2021 (arXiv:2007.12795)
Target: LSST + Planck + CMB S4 lensing, w0waCDM, 10 bins, 50 ell bins, fsky=0.35

### Worker plan
1. **Worker 1**: Modernize infrastructure + science modules (headers, utils, universe, projection_kernel, parameters_fisher, cmb)
2. **Worker 2**: Modernize cmb_lensing_rec.py (vegas __func__ refactoring) and fisher_lsst.py (largest file)
3. **Worker 3**: Modernize drivers + mycorner.py, create clean Fig. 4 reproduction script, test run

## Session History

### Session 1 (2026-04-02) — Project initialization and planning
- Created `.agent/project-context.md` with LaSSI overview and mnu_de linkage
- Reviewed paper (arXiv:2007.12795) — Fig. 4 is baseline w0waCDM contours
- Thorough codebase exploration: 16K lines across 15 Python files
- Identified 335+ Python 2 → 3 incompatibilities
- Key issues: 262 print statements, 44 `__func__` state attrs, 9 `<>` operators, 20 reload() calls
- Drafted 3-worker modernization plan
- HPC modules documented in project context
