# LaSSI Fisher Forecast: Mnu-DE Degradation Results

## Key Finding

Marginalizing over dark energy (w0, wa) severely degrades neutrino mass constraints.
The degradation depends strongly on the dataset combination:

| Dataset                | sigma(Mnu) LCDM+Mnu | sigma(Mnu) w0waCDM+Mnu | Degradation |
|------------------------|----------------------|------------------------|-------------|
| LSST 3x2pt (gg,gs,ss) | 20.3 meV             | 68.3 meV               | 3.4x        |
| CMB S4 lensing (kk)   | 22.6 meV             | 343.3 meV              | 15.2x       |
| LSST + CMB lensing     | 19.7 meV             | 44.1 meV               | 2.2x        |

## Interpretation

- **CMB lensing alone** is essentially unable to constrain Mnu in the presence of
  dark energy freedom (15x degradation). The kk auto-spectrum cannot separate
  the effects of Mnu from w0/wa on the lensing power spectrum.

- **LSST 3x2pt** does much better (3.4x degradation) because galaxy clustering
  and galaxy-galaxy lensing provide geometric information (BAO, redshift-space
  distortions in projection) that partially breaks the Mnu-DE degeneracy.

- **LSST + CMB lensing cross-correlations** (kg, ks) further reduce the degradation
  to 2.2x. The cross-spectra add independent lensing kernel measurements at
  different source redshifts, breaking residual Mnu-w0-wa degeneracies.

- The "DE-free" neutrino mass bound (LCDM+Mnu) is ~20 meV regardless of dataset,
  well below the minimum mass allowed by oscillation experiments (~60 meV).
  But with DE freedom, only the combined LSST+CMBlens achieves sigma(Mnu) < 50 meV.

## Connection to mnu_de MCMC results

These Fisher forecasts are the analytic counterpart of the MCMC chains in
`/home/jiaqu/mnu_de/`. The degradation factors can be compared with the
ratio of posterior widths between fixed-DE and free-DE chains. The Fisher
approach isolates the information content of each probe combination,
complementing the MCMC results which include the full non-Gaussian posterior.

## Configuration

- LSST: 10 tomographic bins, 50 ell bins, fsky=0.35, ell_max=1000
- CMB S4: 1 arcmin beam, 1 uK-arcmin noise, lMaxT=3000, lMaxP=5000
- Planck prior on all cosmological parameters
- 130 nuisance parameters (galaxy bias, shear calibration, photo-z) marginalized
- Reproduces Fig. 4 of Schaan, Ferraro & Seljak (2021), arXiv:2007.12795

## Plot locations

All plots are in `/scratch/jiaqu/lassi_fig4/figures/lsst_kgs_nBins10_nL50_magbias_outliers0.1/`:

### Paper reproduction (Fig. 4)
- `contours_lcdm.pdf` — LCDM parameter subspace
- `contours_lcdmw0.pdf` — LCDM + w0
- `contours_lcdmw0wa.pdf` — LCDM + w0 + wa (= paper Fig. 4)
- `contours_lcdmmnu.pdf` — LCDM + Mnu
- `contours_lcdmcurv.pdf` — LCDM + curvature

### Mnu-DE degradation analysis (new)
- `mnu_de_degradation_lsst.pdf` — LSST only: LCDM+Mnu (green) vs w0waCDM+Mnu (orange)
- `mnu_de_degradation_cmblens.pdf` — CMB lensing only: same comparison (blue vs orange)
- `mnu_de_degradation_lsst_cmblens.pdf` — LSST+CMBlens: same comparison (purple vs orange)

## How to extract Mnu constraint numbers programmatically

From within `/scratch/jiaqu/lassi_fig4/`, with `PYTHONPATH=/home/jiaqu/LaSSI`:

```python
from headers import *
from cmb import *
from cmb_lensing_rec import *
from fisher_lsst import *

# Load cached Fisher
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True, PlanckPrior=True, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=10, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=10, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=10, outliers=0.1, derivStepSize=1.)
cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9, lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name="cmbs4")
cmbLensRec = CMBLensRec(cmb, save=False, nProc=4)
fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                  nBins=10, nL=50, fsky=0.35, fNk=cmbLensRec.fN_k_mv,
                  magBias=True, nProc=4, save=False)

# Helper to get marginalized inverse Fisher for a given parameter subspace
def get_invF(fisher, ICosmoPar):
    par = fish.fullPar.copy()
    par.fisher = fisher.copy()
    I = list(ICosmoPar) + list(range(cosmoPar.nPar, fish.fullPar.nPar))
    par = par.extractParams(I, marg=False)
    par = par.extractParams(list(range(len(ICosmoPar))), marg=True)
    return np.linalg.inv(par.fisher)

# Available Fisher matrices:
#   fish.fullPar.fisher       = Planck prior only
#   fish.fisherDataGs         = LSST data (gg, gs, ss)
#   fish.fisherDataGks        = LSST + CMB lensing data (gg, gs, ss, kk, kg, ks)

# Example: LSST, w0waCDM+Mnu
fisherLSST = fish.fullPar.fisher + fish.fisherDataGs
invF = get_invF(fisherLSST, cosmoPar.ILCDMMnuW0Wa)  # 9x9 matrix

# Mnu is index 6 in ILCDMMnuW0Wa = [0,1,2,3,4,5,6,7,8]
mnu_fid = 0.1  # eV (fiducial)
sigma_mnu = np.sqrt(invF[6, 6])  # 1-sigma

# 2-sigma bounds:
mnu_2sigma_upper = mnu_fid + 2 * sigma_mnu
mnu_2sigma_lower = max(0, mnu_fid - 2 * sigma_mnu)  # Mnu >= 0

# Full 2D contour between Mnu and any other parameter (e.g. w0):
# Mnu=index 6, w0=index 7 in the 9-param space
cov_mnu_w0 = invF[np.ix_([6,7], [6,7])]  # 2x2 sub-covariance
# Ellipse: (x-mu)^T Sigma^{-1} (x-mu) = chi2
# 1-sigma: chi2 = 2.30 (2 dof)
# 2-sigma: chi2 = 6.18 (2 dof)

# To get ellipse points:
from matplotlib.patches import Ellipse
eigenvalues, eigenvectors = np.linalg.eigh(cov_mnu_w0)
angle = np.degrees(np.arctan2(eigenvectors[1,0], eigenvectors[0,0]))
# 2-sigma ellipse semi-axes:
a_2sig = 2 * np.sqrt(eigenvalues[0])
b_2sig = 2 * np.sqrt(eigenvalues[1])
# Or sample the ellipse boundary:
theta = np.linspace(0, 2*np.pi, 200)
L = np.linalg.cholesky(cov_mnu_w0)
nsigma = 2
pts = nsigma * L @ np.array([np.cos(theta), np.sin(theta)])
mnu_contour = mnu_fid + pts[0]
w0_contour = -1.0 + pts[1]
```

### Available parameter index sets
- `cosmoPar.ILCDMMnu = range(7)` — [Omega_cdm, Omega_b, As, ns, h, tau, Mnu]
- `cosmoPar.ILCDMMnuW0Wa = range(9)` — above + [w0, wa]
- `cosmoPar.ILCDMW0Wa = [0,1,2,3,4,5,7,8]` — LCDM + w0 + wa (no Mnu)
- `cosmoPar.ILCDMMnuCurv = [0,1,2,3,4,5,6,9]` — LCDM + Mnu + Omega_k

### Scripts
- `/home/jiaqu/LaSSI/scripts/run_fig4.py` — reproduces paper Fig. 4
- `/home/jiaqu/LaSSI/scripts/plot_mnu_de_degradation.py` — Mnu-DE degradation analysis
- `/home/jiaqu/LaSSI/scripts/run_fig4.sh` — SBATCH job script
