#!/usr/bin/env python3
"""Reproduction of the alens_mnu_degradation bar figure, but using the
Cosmo_Cleaner-computed Planck Fisher (9-param = 6-LCDM + {m_nu, w_0, w_a},
B from compute_planck_fisher_cc_ext.py) as the CMB prior in place of
LaSSI's on-disk Fisher_Planck_TT_TE_EE_lowP.txt.

The CC Fisher is 9x9 in {Omega_cdm, Omega_b, A_s, n_s, h, tau, m_nu,
w_0, w_a}. It's converted to LaSSI's native ratio basis (A_s/A_s^fid)
and embedded as the top-left 9x9 of a 10x10 cosmo prior; the Omega_k
row/col is left zero (CC has no Omega_k prior; Omega_k is also excluded
from the bar-plot subspaces so this does not affect the figure).

LSST 3x2pt and 6x2pt data Fishers are reused from cache (no recompute).

Writes: $LASSI_FISHER_OUT/mnu_degradation_cosmocleaner.pdf
"""

import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)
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

# ---- Build fullPar exactly as LaSSI does (same as alens_mnu_degradation_bar.py) ----
nBins = 10
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)
nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy()
fullPar.addParams(nuisancePar)
assert fullPar.nPar == 140

F_prior_base = fullPar.fisher.copy()  # contains stored 10x10 Planck in top-left

# ---- Build the CC prior in LaSSI's native 10x10 cosmo basis ----
A_S_FID = 2.105e-9

d = np.load(os.path.join(OUT_DIR, 'planck_fisher_compare/fishers_10param_alens.npz'))
# Loaded matrix is 10x10 in {9 cosmo + A_lens}. Slice the top-left 9x9:
# this corresponds to A_lens fixed at 1 (its row/col dropped).
F_B_abs = d['F_B'][:9, :9]
# Convert from absolute-As basis -> LaSSI's A_s/A_s^fid basis.
# Only the A_s axis (index 2) is rescaled; other params pass through.
J = np.eye(9)
J[2, 2] = A_S_FID
F_B_lassi9 = J.T @ F_B_abs @ J

# Embed into 10x10 cosmo prior: Omega_k row/col stays zero (excluded from
# the bar-plot subspaces and not constrained by CC).
F_prior_cc_10 = np.zeros((10, 10))
F_prior_cc_10[:9, :9] = F_B_lassi9

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_stored = F_prior_base.copy()
F_prior_cc = swap(F_prior_cc_10)

# ---- Load cached LSST data Fishers ----
F_3x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
F_6x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')

combos = {
    ('3x2pt', 'stored'): F_prior_stored + F_3x2,
    ('3x2pt', 'cc'):     F_prior_cc     + F_3x2,
    ('6x2pt', 'stored'): F_prior_stored + F_6x2,
    ('6x2pt', 'cc'):     F_prior_cc     + F_6x2,
}

def cosmo_fisher_marg_nuis(F_full):
    cov = np.linalg.inv(F_full)
    return np.linalg.inv(cov[:10, :10])

F_cosmo = {k: cosmo_fisher_marg_nuis(v) for k, v in combos.items()}

I_LCDMMnu     = list(cosmoPar.ILCDMMnu)       # [0..6]
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)   # [0..8]
iMnu_in_LCDMMnu     = I_LCDMMnu.index(6)
iMnu_in_LCDMMnuW0Wa = I_LCDMMnuW0Wa.index(6)

def sigma_mnu(F_cosmo_10, IPar, iMnu):
    F_sub = F_cosmo_10[np.ix_(IPar, IPar)]
    cov_sub = np.linalg.inv(F_sub)
    return np.sqrt(cov_sub[iMnu, iMnu])

results = {}
for key, Fc in F_cosmo.items():
    s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_in_LCDMMnu)
    s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_in_LCDMMnuW0Wa)
    results[key] = (s_lcdm, s_w0wa)

MNU_BASE = 0.06
print(f'Using m_nu fiducial = {MNU_BASE} eV.\n')
print(f'{"combo":22s} {"sigma_LCDM":>12s} {"sigma_w0wa":>12s} '
      f'{"2s_up_LCDM":>12s} {"2s_up_w0wa":>12s} {"R":>6s}')
for key, (s1, s2) in results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{str(key):22s} {s1:12.4e} {s2:12.4e} {u1:12.4f} {u2:12.4f} {s2/s1:6.2f}')

# ---- Plot: 2 bars (one per dataset), CC prior only, same style as reference ----
DATA_ORDER = ['3x2pt', '6x2pt']
DATA_LABEL = {'3x2pt': r'CMB + LSST 3$\times$2pt' + '\n' + r'($gg, g\gamma, \gamma\gamma$)',
              '6x2pt': r'CMB + LSST + CMB-S4' + '\n' + r'(6$\times$2pt)'}

fig, ax = plt.subplots(figsize=(8, 6))

xs = np.arange(len(DATA_ORDER)) * 1.2
bar_width = 0.55
u_max = 0.0
for x, d in zip(xs, DATA_ORDER):
    s_lcdm, s_w0wa = results[(d, 'cc')]
    u_lcdm = MNU_BASE + 2.0 * s_lcdm
    u_w0wa = MNU_BASE + 2.0 * s_w0wa
    u_max = max(u_max, u_w0wa)
    ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
           edgecolor='#7a1a1a', linewidth=0.8)
    ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
           color='#e05a47', hatch='///', edgecolor='#7a1a1a', linewidth=0.8)
    R = s_w0wa / s_lcdm
    ax.text(x, u_w0wa + 0.010, f'R = {R:.1f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
            ha='center', va='center', fontsize=11,
            color='white', fontweight='bold')
    ax.text(x, u_w0wa - 0.006, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
            ha='center', va='top', fontsize=9, color='#5a0d0d')

ax.set_xticks(xs)
ax.set_xticklabels([DATA_LABEL[d] for d in DATA_ORDER], fontsize=11)
ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
ax.set_ylim(0, max(u_max * 1.4, 0.40))
ax.grid(axis='y', alpha=0.3)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'mnu_degradation_cosmocleaner.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
