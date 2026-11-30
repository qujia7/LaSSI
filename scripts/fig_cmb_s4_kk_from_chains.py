#!/usr/bin/env python3
"""Two-bar plot: CMB + CMB-S4 C_L^kk (auto), with A_L fixed vs marginalised.

Mirrors mnu_de bars 3 and 4 (2pt+4pt vs 4pt-only) but using LaSSI's
CMB-S4 lensing auto-spectrum as the external C_L^kk instead of the
ACT-DR6+Planck+SPT actplanckspt3g likelihood used in mnu_de.

Setup:
  * Planck prior: chain-derived Fisher (Session 19)
      - chain_afix        : A_L fixed at 1 (mnude_cmb_only chain)
      - chain_Alens_marg  : A_L marginalised (cmb_mnude_Alens chain)
  * Data Fisher: kk-only subblock of LaSSI's cached 6x2pt derivatives/cov
      - CMB-S4 spec: beam 1 arcmin, noise 1 uK-arcmin, f_sky 0.35,
        L_max = 1000 (per run_fig4.py / driver_fisher_lsst_mnu060.py)
      - Extracted as rows/cols 0:nKK*nL = 0:50 of the 11550-element data
        vector (kk block at the head).

Selection of LSST Fisher cache via $LSST_FISHER_SUFFIX ('' or 'mnu060').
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

# ---- LSST cache selection ----
SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', '').strip()
if SUFFIX == 'mnu060':
    MNU_BASE = 0.06
    MNU_FID = 0.06
    HIERARCHY = 'degenerate'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060'
else:
    MNU_BASE = 0.1001
    MNU_FID = 0.1001
    HIERARCHY = 'normal'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'

print(f'[fig_cmb_s4_kk_from_chains] cache={cache_name}, '
      f'mnu_fid={MNU_FID}, hierarchy={HIERARCHY}', flush=True)

# ---- 140-dim parameter space (same as fig7_from_chains.py) ----
nBins = 10
nL = 50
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

# ---- Load cached derivatives and covariance ----
dDatadPar_path = f'output/dDatadPar/dDatadPar_{cache_name}'
cov_path = f'output/cov/{cache_name}_cov.npy'

print(f'Loading derivatives from {dDatadPar_path}...', flush=True)
derivs = np.genfromtxt(dDatadPar_path)     # (140, 11550)
print(f'  shape {derivs.shape}', flush=True)

print(f'Loading cov from {cov_path}...', flush=True)
cov = np.load(cov_path)                    # (11550, 11550)
print(f'  shape {cov.shape}', flush=True)

# ---- Extract kk-only block and compute CMB-S4 kk Fisher ----
# Data vector layout: nKK*nL + nKG*nL + nKS*nL + nGG*nL + nGS*nL + nSS*nL
# nKK=1 (single kk auto), nL=50. So kk block is rows/cols [0:50].
nKK = 1
kk_slice = slice(0, nKK * nL)

cov_kk = cov[kk_slice, kk_slice]           # (50, 50)
derivs_kk = derivs[:, kk_slice]            # (140, 50)
invCov_kk = np.linalg.inv(cov_kk)

F_kk = derivs_kk @ invCov_kk @ derivs_kk.T  # (140, 140)
print(f'F_kk shape: {F_kk.shape}, finite={np.all(np.isfinite(F_kk))}', flush=True)

# ---- Planck prior sources ----
PRIOR_SOURCES = {
    'chain_afix':       os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu.txt'),
    'chain_Alens_marg': os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt'),
}


def load_prior_10(path):
    F = np.genfromtxt(path)
    if F.shape == (11, 11):
        return F[:10, :10]
    return F


def load_prior_marg_alens(path):
    F = np.genfromtxt(path)
    assert F.shape == (11, 11)
    C = np.linalg.inv(F)
    return np.linalg.inv(C[:10, :10])


priors_10 = {
    'chain_afix':       load_prior_10(PRIOR_SOURCES['chain_afix']),
    'chain_Alens_marg': load_prior_marg_alens(PRIOR_SOURCES['chain_Alens_marg']),
}


def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F


def cosmo_fisher_marg_nuis(F_full):
    C = np.linalg.inv(F_full)
    return np.linalg.inv(C[:10, :10])


I_LCDMMnu = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_LCDM = I_LCDMMnu.index(6)
iMnu_W0Wa = I_LCDMMnuW0Wa.index(6)


def sigma_mnu(F10, IPar, iMnu):
    F = F10[np.ix_(IPar, IPar)]
    return np.sqrt(np.linalg.inv(F)[iMnu, iMnu])


# ---- Evaluate both bars ----
results = {}
for label, F_prior_10 in priors_10.items():
    F_full = swap(F_prior_10) + F_kk
    Fc = cosmo_fisher_marg_nuis(F_full)
    s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_LCDM)
    s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_W0Wa)
    results[label] = (s_lcdm, s_w0wa)

# ---- Report ----
print(f'\nCMB prior (chain) + CMB-S4 C_L^kk only. mnu_fid = {MNU_BASE} eV.\n')
print(f'{"config":22s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"2s_LCDM":>10s} {"2s_w0wa":>10s} {"R":>6s}')
print('-' * 70)
LABELS_TITLES = {
    'chain_afix':       'CMB + C$_L^{\\kappa\\kappa}$ S4',
    'chain_Alens_marg': 'CMB + A$_{\\rm lens}$ + C$_L^{\\kappa\\kappa}$ S4',
}
BAR_ORDER = ['chain_afix', 'chain_Alens_marg']
for key in BAR_ORDER:
    s1, s2 = results[key]
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{key:22s} {s1:10.4e} {s2:10.4e} {u1:10.4f} {u2:10.4f} {s2/s1:6.2f}')

# ---- Plot ----
fig, ax = plt.subplots(figsize=(7, 6))

xs = np.arange(len(BAR_ORDER)) * 1.2
bar_width = 0.6
u_max = max(MNU_BASE + 2.0 * max(s1, s2) for s1, s2 in results.values())

for x, key in zip(xs, BAR_ORDER):
    s_lcdm, s_w0wa = results[key]
    u_lcdm = MNU_BASE + 2.0 * s_lcdm
    u_w0wa = MNU_BASE + 2.0 * s_w0wa
    ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
           edgecolor='#7a1a1a', linewidth=0.9)
    ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
           color='#e05a47', hatch='///',
           edgecolor='#7a1a1a', linewidth=0.9)
    R = s_w0wa / s_lcdm
    ax.text(x, u_w0wa + 0.008, f'R = {R:.2f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.text(x, u_w0wa - 0.004, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
            ha='center', va='top', fontsize=10, color='#5a0d0d')
    ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
            ha='center', va='center', fontsize=11,
            color='white', fontweight='bold')

ax.set_xticks(xs)
ax.set_xticklabels([LABELS_TITLES[k] for k in BAR_ORDER], fontsize=11)
ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
ax.set_ylim(0, u_max * 1.35)
ax.grid(axis='y', alpha=0.3)
ax.set_title('LaSSI CMB-S4 $C_L^{\\kappa\\kappa}$ only (chain Planck prior)',
             fontsize=12, pad=10)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper right', fontsize=11, frameon=True)

plt.tight_layout()
tag = f'_{SUFFIX}' if SUFFIX else ''
out_path = os.path.join(PLOT_DIR, f'cmb_s4_kk_from_chains{tag}.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}', flush=True)
