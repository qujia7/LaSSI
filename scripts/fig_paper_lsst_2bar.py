#!/usr/bin/env python3
"""2-bar LSST outlook (paper-style): LSST 3x2pt vs LSST 6x2pt with
chain Planck prior (A_L marg, mnu_fid=0.06).

Bars:
  1. CMB + A_L + LSST 3x2pt (gamma gamma, gamma g, gg)
  2. CMB + A_L + LSST 6x2pt (kk, kg, k gamma, gg, g gamma, gamma gamma)

Styling matches fig_paper_lsst_3bar.py: dejavuserif font, w0wa label
inside the bar, R to 2 decimals, legend upper-right.
"""
import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')
OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(PLOT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT); os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
if SUFFIX == 'mnu060':
    MNU_BASE = 0.06; MNU_FID = 0.06; HIERARCHY = 'degenerate'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060'
else:
    MNU_BASE = 0.1001; MNU_FID = 0.1001; HIERARCHY = 'normal'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'

nBins = 10; nL = 50

cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)
nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy(); fullPar.addParams(nuisancePar)
F_prior_base = fullPar.fisher.copy()

F_3x2_gs = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gs.txt')
F_6x2    = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gks.txt')

# Planck chain prior with A_L marginalised
F11 = np.genfromtxt(os.path.join(OUT_DIR,
                    'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt'))
F_prior_10 = np.linalg.inv(np.linalg.inv(F11)[:10, :10])

def swap(p10):
    F = F_prior_base.copy(); F[:10, :10] = p10; return F
def marg_nuis(F): return np.linalg.inv(np.linalg.inv(F)[:10, :10])

I_LCDMMnu     = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iM1 = I_LCDMMnu.index(6); iM2 = I_LCDMMnuW0Wa.index(6)
def sigma_mnu(F10, IPar, iMnu):
    return np.sqrt(np.linalg.inv(F10[np.ix_(IPar, IPar)])[iMnu, iMnu])

BARS = [
    ('CMB + $A_L$ + LSST 3$\\times$2pt\n' r'($\gamma\gamma, \gamma g, gg$)',
     F_3x2_gs),
    ('CMB + $A_L$ + LSST 6$\\times$2pt\n'
     r'($\kappa\kappa, \kappa g, \kappa\gamma, gg, g\gamma, \gamma\gamma$)',
     F_6x2),
]

results = []
for label, F_data in BARS:
    Fc = marg_nuis(swap(F_prior_10) + F_data)
    s1 = sigma_mnu(Fc, I_LCDMMnu, iM1)
    s2 = sigma_mnu(Fc, I_LCDMMnuW0Wa, iM2)
    results.append((label, s1, s2))

print(f'\n2-bar LSST outlook, A_L marg, chain prior, mnu_fid={MNU_BASE} eV.\n')
print(f'{"bar":40s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"2s_LCDM":>10s} {"2s_w0wa":>10s} {"R":>6s}')
print('-' * 95)
for label, s1, s2 in results:
    u1 = MNU_BASE + 2*s1; u2 = MNU_BASE + 2*s2
    flat = label.replace('\n', ' ')[:40]
    print(f'{flat:40s} {s1:10.4e} {s2:10.4e} {u1:10.4f} {u2:10.4f} {s2/s1:6.2f}')

# Paper-style plot (matches mnu_de/plots/dh_bar.py)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'mathtext.fontset': 'dejavusans',
})

fig, ax = plt.subplots(figsize=(6.0, 5.0))
xs = np.arange(len(results))
width = 0.5
u_max = max(MNU_BASE + 2*max(s1, s2) for _, s1, s2 in results)

for x, (label, s_lcdm, s_w0wa) in zip(xs, results):
    u_lcdm = MNU_BASE + 2*s_lcdm
    u_w0wa = MNU_BASE + 2*s_w0wa

    ax.bar(x, u_lcdm, width, color='royalblue',
           edgecolor='none', zorder=3)
    if u_w0wa > u_lcdm:
        ax.bar(x, u_w0wa - u_lcdm, width, bottom=u_lcdm,
               color='tomato', edgecolor='darkred',
               linewidth=1.5, hatch='///', zorder=4)
    ax.bar(x, u_w0wa, width, fill=False, edgecolor='darkred',
           linewidth=1.5, zorder=5)

    ytext = min(u_lcdm, 0.5) * 0.5
    ax.text(x, ytext,
            r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.2f}',
            ha='center', va='center', fontsize=10,
            color='white', fontweight='bold', zorder=6)

    top = max(u_lcdm, u_w0wa)
    R = s_w0wa / s_lcdm
    ax.text(x, top + 0.03, f'$R = {R:.2f}$',
            ha='center', va='bottom', fontsize=11,
            fontweight='bold', color='black')
    ax.text(x, top + 0.005,
            r'$w_0 w_a$: ' + f'{u_w0wa:.2f}',
            ha='center', va='bottom', fontsize=9, color='darkred')

ax.set_xticks(xs)
ax.set_xticklabels([l for l, _, _ in results], fontsize=9)
ax.set_ylabel(r'$2\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=13)
ax.set_ylim(0, u_max * 1.30)
ax.grid(axis='y', alpha=0.3, zorder=0)

legend_elems = [
    Patch(facecolor='royalblue', edgecolor='none',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='tomato', edgecolor='darkred', hatch='///', alpha=0.7,
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, fontsize=10, loc='upper right',
          framealpha=0.9)

plt.tight_layout()
tag = f'_{SUFFIX}' if SUFFIX else ''
out_path = os.path.join(PLOT_DIR, f'fig_paper_lsst_2bar{tag}.pdf')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved {out_path}')
