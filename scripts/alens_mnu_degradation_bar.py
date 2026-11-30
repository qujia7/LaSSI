#!/usr/bin/env python3
"""2-sigma upper limit on Sum m_nu, split into LCDM+mnu and w0wa-degradation
contributions, for Planck + LSST 3x2pt and Planck + LSST + CMB lensing
(6x2pt). Three Planck prior variants per data case:

  - 'stored' : LaSSI's stored Planck prior (Alens not a parameter)
  - 'Afix'   : our CAMB 11x11 with Alens fixed (row/col dropped)
  - 'Amarg'  : our CAMB 11x11 with Alens marginalized via Schur complement

Plot style mirrors the user's reference figure:
  blue bar = 2-sigma upper limit in LCDM+mnu
  red hatched top = additional 2-sigma degradation when w0,wa are freed
  R = sigma(mnu, w0waCDM) / sigma(mnu, LCDM)

Writes:
  $LASSI_FISHER_OUT/alens_mnu_degradation.pdf

User asked whether R goes *down* when Alens is marginalized. If LSST
already absorbs the Alens effect (as the contour comparison suggested),
R should be essentially unchanged across the three prior variants.
"""

import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- Build fullPar exactly as LaSSI does ----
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

F_prior_base = fullPar.fisher.copy()

# ---- CAMB 11x11 -> Afix / Amarg ----
F_camb11 = np.genfromtxt(os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_withAlens.txt'))
F_camb_afix = F_camb11[:10, :10]
FAA = F_camb11[10, 10]
FAi = F_camb11[10, :10]
F_camb_amarg = F_camb_afix - np.outer(FAi, FAi) / FAA

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_stored = F_prior_base.copy()
F_prior_afix   = swap(F_camb_afix)
F_prior_amarg  = swap(F_camb_amarg)

# ---- Load cached LSST data Fishers ----
F_3x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
F_6x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')

combos = {
    ('3x2pt', 'stored'): F_prior_stored + F_3x2,
    ('3x2pt', 'afix'):   F_prior_afix   + F_3x2,
    ('3x2pt', 'amarg'):  F_prior_amarg  + F_3x2,
    ('6x2pt', 'stored'): F_prior_stored + F_6x2,
    ('6x2pt', 'afix'):   F_prior_afix   + F_6x2,
    ('6x2pt', 'amarg'):  F_prior_amarg  + F_6x2,
}
# Marginalize nuisances -> 10x10 cosmo Fisher (NOT cov — we want Fisher here
# so we can restrict to a subspace by slicing)
# To get the nuisance-marginalized cosmo Fisher:
#   F_cosmo = [F_inv_full[cosmo, cosmo]]^-1
def cosmo_fisher_marg_nuis(F_full):
    cov = np.linalg.inv(F_full)
    return np.linalg.inv(cov[:10, :10])

F_cosmo = {k: cosmo_fisher_marg_nuis(v) for k, v in combos.items()}

# ---- Extract sigma(mnu) in LCDM+Mnu (7 params) and LCDM+Mnu+w0+wa (9 params)
#      subspaces by taking sub-Fisher and inverting ----
I_LCDMMnu     = list(cosmoPar.ILCDMMnu)       # [0..6]
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)   # [0..8]
# index of m_nu within each subspace (it sits at position 6 in the 10-D vector
# and thus also at position 6 inside both restricted subspaces)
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

# ---- Tabulate ----
MNU_BASE = 0.06   # eV, fiducial used for "2-sigma upper limit" convention
print(f'Using m_nu fiducial = {MNU_BASE} eV for 2-sigma upper limits.')
print(f'\n{"combo":20s} {"sigma_LCDM":>12s} {"sigma_w0wa":>12s} '
      f'{"2s_up_LCDM":>12s} {"2s_up_w0wa":>12s} {"R":>6s}')
for key, (s1, s2) in results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    R = s2 / s1
    print(f'{str(key):20s} {s1:12.4e} {s2:12.4e} {u1:12.4f} {u2:12.4f} {R:6.2f}')

# ---- Plot: 6 stacked bars (3 priors x 2 datasets) ----
PRIOR_ORDER = ['stored', 'afix', 'amarg']
PRIOR_LABEL = {'stored': 'Planck stored',
               'afix':   'CAMB ($A_L$ fixed)',
               'amarg':  'CAMB ($A_L$ marg)'}
DATA_ORDER = ['3x2pt', '6x2pt']
DATA_LABEL = {'3x2pt': r'CMB + LSST 3$\times$2pt' + '\n' + r'($gg, g\gamma, \gamma\gamma$)',
              '6x2pt': r'CMB + LSST + CMB-S4' + '\n' + r'(6$\times$2pt)'}

fig, ax = plt.subplots(figsize=(11, 6.5))
x_positions = []
x_labels_lv1 = []  # prior labels (inner)
x_labels_lv2_pos = []  # data label positions (outer)
x_labels_lv2 = []

group_gap = 0.8
bar_width = 0.55
x = 0.0
for d in DATA_ORDER:
    group_start = x
    for p in PRIOR_ORDER:
        s_lcdm, s_w0wa = results[(d, p)]
        u_lcdm = MNU_BASE + 2.0 * s_lcdm
        u_w0wa = MNU_BASE + 2.0 * s_w0wa
        # blue stack: full LCDM 2-sigma upper limit (from 0)
        ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
               edgecolor='#7a1a1a', linewidth=0.8)
        # red hatched: degradation (from u_lcdm to u_w0wa)
        ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
               color='#e05a47', hatch='///',
               edgecolor='#7a1a1a', linewidth=0.8)
        # R annotation
        R = s_w0wa / s_lcdm
        ax.text(x, u_w0wa + 0.008, f'R = {R:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                color='#222')
        # value labels
        ax.text(x, u_lcdm / 2.0, f'{u_lcdm:.3f}',
                ha='center', va='center', fontsize=9,
                color='white', fontweight='bold')
        ax.text(x, u_w0wa - 0.005, f'{u_w0wa:.3f}',
                ha='center', va='top', fontsize=8, color='#5a0d0d')
        x_positions.append(x)
        x_labels_lv1.append(PRIOR_LABEL[p])
        x += 1.0
    # group label
    x_labels_lv2_pos.append((group_start + x - 1.0) / 2.0)
    x_labels_lv2.append(DATA_LABEL[d])
    x += group_gap

ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels_lv1, rotation=20, fontsize=10)
# second-level (dataset) labels via secondary annotation
ymax = max(u_w0wa for (_, (_, u_w0wa)) in ((k, (r[0], MNU_BASE + 2.0 * r[1])) for k, r in results.items()))
for pos, lab in zip(x_labels_lv2_pos, x_labels_lv2):
    ax.text(pos, -0.035 * ymax * 2, lab, ha='center', va='top',
            fontsize=11, transform=ax.transData)

ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
ax.set_ylim(0, max(ymax * 1.35, 0.40))
ax.grid(axis='y', alpha=0.3)

# legend
from matplotlib.patches import Patch
legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'alens_mnu_degradation.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
