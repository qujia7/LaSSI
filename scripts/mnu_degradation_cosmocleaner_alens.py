#!/usr/bin/env python3
"""Same bar figure style as mnu_degradation_cosmocleaner.py, but adds the
A_lens-marginalized Cosmo_Cleaner Planck prior as an extra bar per
dataset. Arrows show the +A_lens-marg degradation.

Four bars total:
  (3x2pt, A_lens fixed=1)   (3x2pt, A_lens marginalized)
  (6x2pt, A_lens fixed=1)   (6x2pt, A_lens marginalized)

Both prior variants come from the same CC 10-param Fisher
(/scratch/jiaqu/lassi_fisher/planck_fisher_compare/fishers_10param_alens.npz):
  - afix  : top-left 9x9 block (drop A_lens row/col -> A_lens fixed at 1)
  - amarg : Schur complement  F[:9,:9] - F[:9,9] * F[9,:9] / F[9,9]

LSST 3x2pt and 6x2pt data Fishers are reused from cache.

Writes: $LASSI_FISHER_OUT/mnu_degradation_cosmocleaner_alens.pdf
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
from matplotlib.patches import Patch, FancyArrowPatch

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

F_prior_base = fullPar.fisher.copy()  # 10x10 stored Planck in top-left

# ---- Load CC 10-param Fisher, derive afix and amarg ----
A_S_FID = 2.105e-9
d = np.load(os.path.join(OUT_DIR, 'planck_fisher_compare/fishers_10param_alens.npz'))
F10 = d['F_B']                 # 10x10: 9 cosmo + A_lens
F9_afix  = F10[:9, :9]
FAA = F10[9, 9]
FAi = F10[9, :9]
F9_amarg = F9_afix - np.outer(FAi, FAi) / FAA

# Convert absolute-A_s basis -> LaSSI A_s/A_s^fid basis (index 2 only).
J = np.eye(9)
J[2, 2] = A_S_FID
F9_afix_lassi  = J.T @ F9_afix  @ J
F9_amarg_lassi = J.T @ F9_amarg @ J

def embed_9_into_10(F9):
    """Place 9x9 cosmo block into the top-left of a 10x10; Omega_k row/col
    stays zero (excluded from bar-plot subspaces)."""
    F = np.zeros((10, 10))
    F[:9, :9] = F9
    return F

F_prior_afix_10  = embed_9_into_10(F9_afix_lassi)
F_prior_amarg_10 = embed_9_into_10(F9_amarg_lassi)

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_afix  = swap(F_prior_afix_10)
F_prior_amarg = swap(F_prior_amarg_10)

# ---- Load cached LSST data Fishers ----
F_3x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
F_6x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')

combos = {
    ('3x2pt', 'afix'):  F_prior_afix  + F_3x2,
    ('3x2pt', 'amarg'): F_prior_amarg + F_3x2,
    ('6x2pt', 'afix'):  F_prior_afix  + F_6x2,
    ('6x2pt', 'amarg'): F_prior_amarg + F_6x2,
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

# ---- Plot: 4 bars in 2 groups, arrows showing +A_lens-marg shift ----
DATA_ORDER = ['3x2pt', '6x2pt']
PRIOR_ORDER = ['afix', 'amarg']
DATA_LABEL = {'3x2pt': r'CMB + LSST 3$\times$2pt' + '\n' + r'($gg, g\gamma, \gamma\gamma$)',
              '6x2pt': r'CMB + LSST + CMB-S4' + '\n' + r'(6$\times$2pt)'}
PRIOR_SUBLABEL = {'afix':  r'$A_L$ fixed',
                  'amarg': r'$A_L$ marg'}

fig, ax = plt.subplots(figsize=(10, 6.5))
bar_width = 0.55
inner_gap = 0.1
group_gap = 1.2
u_max = 0.0

x_positions = []
x_labels = []
group_centers = []
bar_tops = {}   # (d, prior) -> top y (u_w0wa)

x = 0.0
for d in DATA_ORDER:
    group_start = x
    for p in PRIOR_ORDER:
        s_lcdm, s_w0wa = results[(d, p)]
        u_lcdm = MNU_BASE + 2.0 * s_lcdm
        u_w0wa = MNU_BASE + 2.0 * s_w0wa
        u_max = max(u_max, u_w0wa)
        ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
               edgecolor='#7a1a1a', linewidth=0.8)
        ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
               color='#e05a47', hatch='///', edgecolor='#7a1a1a', linewidth=0.8)
        R = s_w0wa / s_lcdm
        ax.text(x, u_w0wa + 0.010, f'R = {R:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
                ha='center', va='center', fontsize=9,
                color='white', fontweight='bold')
        ax.text(x, u_w0wa - 0.005, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
                ha='center', va='top', fontsize=8, color='#5a0d0d')
        x_positions.append(x)
        x_labels.append(PRIOR_SUBLABEL[p])
        bar_tops[(d, p)] = u_w0wa
        x += bar_width + inner_gap
    group_centers.append((group_start + (x - bar_width - inner_gap)) / 2.0)
    x += group_gap

# Arrows: afix -> amarg at each dataset, anchored above the bars
arrow_y_offset = 0.05
for d in DATA_ORDER:
    idx_a = DATA_ORDER.index(d) * 2
    x_afix  = x_positions[idx_a]
    x_amarg = x_positions[idx_a + 1]
    y_a = bar_tops[(d, 'afix')]
    y_m = bar_tops[(d, 'amarg')]
    # Arrow from a to m at a fixed y above both bar tops
    y_anchor = max(y_a, y_m) + arrow_y_offset
    arrow = FancyArrowPatch(
        (x_afix, y_anchor), (x_amarg, y_anchor),
        arrowstyle='-|>', mutation_scale=18,
        color='#333', linewidth=1.5,
    )
    ax.add_patch(arrow)
    ax.text((x_afix + x_amarg) / 2.0, y_anchor + 0.006,
            r'$+A_L$ marg',
            ha='center', va='bottom', fontsize=10, color='#333',
            fontweight='bold')

# Sub-labels (A_L fixed / A_L marg) just below x-axis
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=10)

# Dataset labels below the sub-labels
y_group_label = -0.06 * max(u_max * 1.45, 0.40)
for xc, d in zip(group_centers, DATA_ORDER):
    ax.text(xc, y_group_label, DATA_LABEL[d],
            ha='center', va='top', fontsize=11,
            transform=ax.transData)

ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
ax.set_ylim(0, max(u_max * 1.45, 0.40))
ax.grid(axis='y', alpha=0.3)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'mnu_degradation_cosmocleaner_alens.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
