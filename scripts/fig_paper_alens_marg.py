#!/usr/bin/env python3
"""Paper-quality 3-bar forecast: Planck chain prior (A_lens marginalised)
combined with LaSSI data Fishers, showing the mnu degradation R from
freeing (w0, wa). Bars:

  1. CMB + LSST 3x2pt
  2. CMB + C_L^kk (CMB-S4)
  3. CMB + LSST + C_L^kk (6x2pt = 3x2pt + kappa auto + kg/ks cross)

All bars use the chain-derived `cmb_mnude_Alens` prior with A_L
marginalised (Schur complement). LSST derivatives/cov come from the
mnu060 LaSSI cache (mnu_fid = 0.06).

Select LSST cache via $LSST_FISHER_SUFFIX (default 'mnu060').
Writes PDF to $MNU_DE_PLOT_DIR (default /home/jiaqu/mnu_de/plots).
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- Configuration ----
SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
if SUFFIX.startswith('mnu060'):
    # 'mnu060' = CMB-S4 lensing noise; 'mnu060so5yr' = SO 5-yr noise
    # (driver_fisher_lsst_so5yr.py). Same mnu_fid, same derivatives.
    MNU_BASE = 0.06
    MNU_FID = 0.06
    HIERARCHY = 'degenerate'
    cache_name = f'lsst_kgs_nBins10_nL50_magbias_outliers0.1_{SUFFIX}'
else:
    MNU_BASE = 0.1001
    MNU_FID = 0.1001
    HIERARCHY = 'normal'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'

nBins = 10
nL = 50

# ---- LaSSI parameter space (matches the paper Fig. 7 setup) ----
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)
nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy()
fullPar.addParams(nuisancePar)
assert fullPar.nPar == 140
F_prior_base = fullPar.fisher.copy()

# ---- Data Fishers: cached gs-only 3x2pt (gamma gamma, gamma g, gg),
#                    cached 6x2pt, kk-only extraction, and a custom
#                    CMB-lensing-based 3x2pt (kk, kg, gg) built from
#                    the raw cov + derivatives using the saved lMaxMask.
F_3x2_gs = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gs.txt')
F_6x2 = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gks.txt')

derivs = np.genfromtxt(f'output/dDatadPar/dDatadPar_{cache_name}')
cov = np.load(f'output/cov/{cache_name}_cov.npy')

sizes = np.load(f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy')
nKK, nKG, nKS, nGG, nGS, nSS, _nL = (int(x) for x in sizes)
assert _nL == nL

lMaxMask = np.load(f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_{SUFFIX}.npy')

# Offsets into the data vector (in units of elements, i.e. already × nL)
off_kk = 0
off_kg = off_kk + nKK * nL
off_ks = off_kg + nKG * nL
off_gg = off_ks + nKS * nL
off_gs = off_gg + nGG * nL
off_ss = off_gs + nGS * nL
nData = off_ss + nSS * nL

def fisher_from_mask(keep_mask):
    """Build a Fisher from raw derivs+cov applying a keep_mask
    (True for kept elements). Uses the proper sub-covariance inversion."""
    idx = np.where(keep_mask)[0]
    C_sub = cov[np.ix_(idx, idx)]
    invC = np.linalg.inv(C_sub)
    D = derivs[:, idx]
    return D @ invC @ D.T

# kk-only: kk block and lMax-kept (kk has no lMax cut by design, so all 50
# bins are kept; masking is just the block selection).
keep_kk = np.zeros(nData, dtype=bool)
keep_kk[off_kk:off_kg] = True
keep_kk &= (lMaxMask == 0)
F_kk = fisher_from_mask(keep_kk)

# CMB-lensing-based 3x2pt (kk, kg, gg), with lMax applied where relevant.
keep_kkg = np.zeros(nData, dtype=bool)
keep_kkg[off_kk:off_kg] = True   # kk
keep_kkg[off_kg:off_ks] = True   # kg
keep_kkg[off_gg:off_gs] = True   # gg
keep_kkg &= (lMaxMask == 0)
F_kkg_3x2 = fisher_from_mask(keep_kkg)

# Cosmic shear auto only (ss = gamma gamma). No lMax cut on ss.
keep_ss = np.zeros(nData, dtype=bool)
keep_ss[off_ss:nData] = True
keep_ss &= (lMaxMask == 0)
F_ss = fisher_from_mask(keep_ss)

# ---- Planck chain prior (A_L marginalised) ----
prior_path = os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt')
F11 = np.genfromtxt(prior_path)
assert F11.shape == (11, 11)
# Schur-marginalise A_L: invert 11x11, drop A_L row/col, reinvert.
F_prior_10 = np.linalg.inv(np.linalg.inv(F11)[:10, :10])

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_full = swap(F_prior_10)

def cosmo_fisher_marg_nuis(F_full):
    return np.linalg.inv(np.linalg.inv(F_full)[:10, :10])

I_LCDMMnu = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_LCDM = I_LCDMMnu.index(6)
iMnu_W0Wa = I_LCDMMnuW0Wa.index(6)

def sigma_mnu(F10, IPar, iMnu):
    return np.sqrt(np.linalg.inv(F10[np.ix_(IPar, IPar)])[iMnu, iMnu])

# ---- Three bars ----
BARS = [
    ('CMB + $A_L$ + $C_L^{\\kappa\\kappa}$',                                F_kk),
    ('CMB + $A_L$ + $C_L^{\\gamma\\gamma}$',                                F_ss),
    ('CMB + $A_L$ + LSST 3$\\times$2pt\n' r'($\gamma\gamma, \gamma g, gg$)', F_3x2_gs),
    ('CMB + $A_L$ + LSST 3$\\times$2pt\n' r'($\kappa\kappa, \kappa g, gg$)', F_kkg_3x2),
    ('CMB + $A_L$ + LSST 6$\\times$2pt\n'
     r'($\kappa\kappa, \kappa g, \kappa\gamma, gg, g\gamma, \gamma\gamma$)', F_6x2),
]

results = []
for label, F_data in BARS:
    Fc = cosmo_fisher_marg_nuis(F_prior_full + F_data)
    s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_LCDM)
    s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_W0Wa)
    results.append((label, s_lcdm, s_w0wa))

print(f'\nA_L marginalised, chain prior, mnu_fid = {MNU_BASE} eV.\n')
print(f'{"bar":32s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"2s_LCDM":>10s} {"2s_w0wa":>10s} {"R":>6s}')
print('-' * 90)
for label, s1, s2 in results:
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{label:32s} {s1:10.4e} {s2:10.4e} {u1:10.4f} '
          f'{u2:10.4f} {s2/s1:6.2f}')

# ---- Paper-quality plot ----
plt.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'axes.linewidth': 1.0,
    'font.family': 'serif',
    'mathtext.fontset': 'dejavuserif',
})

fig, ax = plt.subplots(figsize=(11.5, 5.8))

xs = np.arange(len(results)) * 1.15
bar_width = 0.6
u_max = max(MNU_BASE + 2.0 * max(s1, s2) for _, s1, s2 in results)

for x, (label, s_lcdm, s_w0wa) in zip(xs, results):
    u_lcdm = MNU_BASE + 2.0 * s_lcdm
    u_w0wa = MNU_BASE + 2.0 * s_w0wa

    ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
           edgecolor='#7a1a1a', linewidth=1.0)
    ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
           color='#e05a47', hatch='///',
           edgecolor='#7a1a1a', linewidth=1.0)

    R = s_w0wa / s_lcdm
    ax.text(x, u_w0wa + 0.010 * u_max, f'$R = {R:.2f}$',
            ha='center', va='bottom', fontsize=13, fontweight='bold')
    ax.text(x, u_w0wa - 0.010 * u_max,
            r'$w_0 w_a$: ' + f'{u_w0wa:.2f}',
            ha='center', va='top', fontsize=11, color='#5a0d0d')
    ax.text(x, u_lcdm / 2.0,
            r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.2f}',
            ha='center', va='center', fontsize=12,
            color='white', fontweight='bold')

ax.set_xticks(xs)
ax.set_xticklabels([label for label, _, _ in results], fontsize=12)
ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]')
ax.set_ylim(0, u_max * 1.30)
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
ax.tick_params(axis='x', which='both', length=0)  # no tick dashes on xlabels
for spine in ('top', 'right'):
    ax.spines[spine].set_visible(False)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper right', frameon=True,
          framealpha=0.95)

plt.tight_layout()
tag = f'_{SUFFIX}' if SUFFIX else ''
out_path = os.path.join(PLOT_DIR, f'fig7_paper_alens_marg{tag}.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
