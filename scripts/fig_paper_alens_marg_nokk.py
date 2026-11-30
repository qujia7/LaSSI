#!/usr/bin/env python3
"""Companion to fig_paper_alens_marg.py: same chain prior (A_L marg,
mnu_fid=0.06), but DROP the CMB lensing auto C_L^kk from every data
combination. Shows that even without kk auto, k-cross-correlations
(kappa-g, kappa-gamma) still provide significant DE-robustness.

Bars:
  1. CMB + A_L + C_L^{gamma gamma}           (shear auto alone)
  2. CMB + A_L + LSST 3x2pt (gamma gamma, gamma g, gg)
  3. CMB + A_L + (kappa gamma, kappa g, gg)  (kappa-cross 3x2pt)
  4. CMB + A_L + LSST 5x2pt
      (kappa g, kappa gamma, gg, g gamma, gamma gamma)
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

# Cached raw derivs + cov
derivs = np.genfromtxt(f'output/dDatadPar/dDatadPar_{cache_name}')
cov = np.load(f'output/cov/{cache_name}_cov.npy')
lMaxMask = np.load(f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_{SUFFIX}.npy')
sizes = np.load(f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy')
nKK,nKG,nKS,nGG,nGS,nSS,_ = (int(x) for x in sizes)

off_kk = 0
off_kg = off_kk + nKK * nL
off_ks = off_kg + nKG * nL
off_gg = off_ks + nKS * nL
off_gs = off_gg + nGG * nL
off_ss = off_gs + nGS * nL
nData = off_ss + nSS * nL

def mask_fisher(blocks):
    keep = np.zeros(nData, dtype=bool)
    for a, b in blocks:
        keep[a:b] = True
    keep &= (lMaxMask == 0)
    idx = np.where(keep)[0]
    return derivs[:, idx] @ np.linalg.inv(cov[np.ix_(idx, idx)]) @ derivs[:, idx].T

F_ss          = mask_fisher([(off_ss, nData)])                    # gammagamma
F_3x2_gs      = mask_fisher([(off_gg, off_gs), (off_gs, off_ss),
                             (off_ss, nData)])                    # gg, ggamma, gammagamma
F_3x2_kcross  = mask_fisher([(off_kg, off_ks), (off_ks, off_gg),
                             (off_gg, off_gs)])                   # kg, kgamma, gg
F_5x2_nokk    = mask_fisher([(off_kg, off_ks), (off_ks, off_gg),
                             (off_gg, off_gs), (off_gs, off_ss),
                             (off_ss, nData)])                    # everything except kk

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
    ('CMB + $A_L$ + $C_L^{\\gamma\\gamma}$',                                F_ss),
    ('CMB + $A_L$ + LSST 3$\\times$2pt\n' r'($\gamma\gamma, \gamma g, gg$)', F_3x2_gs),
    ('CMB + $A_L$ + 3$\\times$2pt\n' r'($\kappa\gamma, \kappa g, gg$)',      F_3x2_kcross),
    ('CMB + $A_L$ + LSST 5$\\times$2pt\n'
     r'($\kappa g, \kappa\gamma, gg, g\gamma, \gamma\gamma$)',               F_5x2_nokk),
]

results = []
for label, F_data in BARS:
    Fc = marg_nuis(swap(F_prior_10) + F_data)
    s1 = sigma_mnu(Fc, I_LCDMMnu, iM1)
    s2 = sigma_mnu(Fc, I_LCDMMnuW0Wa, iM2)
    results.append((label, s1, s2))

print(f'\n(no C_L^kk) A_L marg, chain prior, mnu_fid={MNU_BASE} eV.\n')
print(f'{"bar":32s} {"s_LCDM":>10s} {"s_w0wa":>10s} {"R":>6s}')
print('-' * 70)
for label, s1, s2 in results:
    u1 = MNU_BASE + 2*s1; u2 = MNU_BASE + 2*s2
    flat = label.replace('\n', ' ')[:32]
    print(f'{flat:32s} {s1:10.4e} {s2:10.4e} {s2/s1:6.2f}')

# Paper plot
plt.rcParams.update({
    'font.size': 13, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12,
    'legend.fontsize': 12, 'axes.linewidth': 1.0,
    'font.family': 'serif', 'mathtext.fontset': 'dejavuserif',
})
fig, ax = plt.subplots(figsize=(10.0, 5.8))
xs = np.arange(len(results)) * 1.15
u_max = max(MNU_BASE + 2*max(s1, s2) for _, s1, s2 in results)

for x, (label, s_lcdm, s_w0wa) in zip(xs, results):
    u_lcdm = MNU_BASE + 2*s_lcdm; u_w0wa = MNU_BASE + 2*s_w0wa
    ax.bar(x, u_lcdm, width=0.6, color='#3e63d6',
           edgecolor='#7a1a1a', linewidth=1.0)
    ax.bar(x, u_w0wa - u_lcdm, width=0.6, bottom=u_lcdm,
           color='#e05a47', hatch='///',
           edgecolor='#7a1a1a', linewidth=1.0)
    R = s_w0wa / s_lcdm
    ax.text(x, u_w0wa + 0.010 * u_max, f'$R = {R:.2f}$',
            ha='center', va='bottom', fontsize=13, fontweight='bold')
    ax.text(x, u_w0wa - 0.010 * u_max, r'$w_0 w_a$: ' + f'{u_w0wa:.2f}',
            ha='center', va='top', fontsize=11, color='#5a0d0d')
    ax.text(x, u_lcdm / 2., r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.2f}',
            ha='center', va='center', fontsize=12,
            color='white', fontweight='bold')

ax.set_xticks(xs)
ax.set_xticklabels([l for l, _, _ in results], fontsize=11)
ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]')
ax.set_ylim(0, u_max * 1.30)
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=0.3, linewidth=0.5)
ax.tick_params(axis='x', length=0)
for s in ('top', 'right'): ax.spines[s].set_visible(False)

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
out_path = os.path.join(PLOT_DIR, f'fig7_paper_alens_marg_nokk{tag}.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
