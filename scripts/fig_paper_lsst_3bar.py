#!/usr/bin/env python3
"""3-bar LSST outlook: chain Planck prior (A_L marg, mnu_fid=0.06) +
three LSST x CMB-S4 lensing data combinations.

Bars:
  1. CMB + A_L + LSST 3x2pt (gamma gamma, gamma g, gg)
  2. CMB + A_L + LSST 3x2pt (kappa kappa, kappa g, gg)
  3. CMB + A_L + LSST 6x2pt (kappa kappa, kappa g, kappa gamma,
                             gg, g gamma, gamma gamma)

Same Fisher / cache machinery as fig_paper_alens_marg.py; just three
of its five bars selected.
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
from scipy.stats import norm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Mercurial "Neptune Blue / Volt" scheme, shared with mnu_de/plots bar figures
C_LCDM = "#1C77D2"        # boot blue: LCDM bars
C_W0WA = "#C8E11C"        # volt green: w0wa degradation segment
C_W0WA_EDGE = "#5F6B00"   # dark olive: edges, hatch, w0wa annotations


def upper_95(mu, sigma):
    """95% one-sided credible UL from N(mu, sigma^2) truncated at 0."""
    return mu + sigma * norm.ppf(0.95 + 0.05 * norm.cdf(-mu / sigma))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT); os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
# SIGMA_AXIS=1: plot sigma(mnu) directly instead of the 95% one-sided UL;
# output filename gains a '_sigma' tag. Unset -> behavior unchanged.
SIGMA_AXIS = os.environ.get('SIGMA_AXIS', '').strip().lower() not in ('', '0', 'false')
if SUFFIX.startswith('mnu060'):
    # 'mnu060' = CMB-S4 lensing noise; 'mnu060so5yr' = SO 5-yr noise
    MNU_BASE = 0.06; MNU_FID = 0.06; HIERARCHY = 'degenerate'
    cache_name = f'lsst_kgs_nBins10_nL50_magbias_outliers0.1_{SUFFIX}'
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

# Cached pre-built Fishers
F_3x2_gs = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gs.txt')
F_6x2    = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gks.txt')

# Build the kappa-based 3x2pt (kk, kg, gg) from raw derivs+cov+lMaxMask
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

F_kkg_3x2 = mask_fisher([(off_kk, off_kg), (off_kg, off_ks),
                         (off_gg, off_gs)])      # kk, kg, gg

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
    (r'CMB + $A_{\rm lens}$ + LSST' '\n'
     r'3$\times$2pt ($\gamma\gamma, \gamma g, gg$)',
     F_3x2_gs),
    (r'CMB + $A_{\rm lens}$ + LSST' '\n'
     r'3$\times$2pt ($\kappa\kappa, \kappa g, gg$)',
     F_kkg_3x2),
    (r'CMB + $A_{\rm lens}$ + LSST' '\n'
     r'6$\times$2pt ($\kappa\kappa, \kappa g, \kappa\gamma, gg, g\gamma, \gamma\gamma$)',
     F_6x2),
]

results = []
for label, F_data in BARS:
    Fc = marg_nuis(swap(F_prior_10) + F_data)
    s1 = sigma_mnu(Fc, I_LCDMMnu, iM1)
    s2 = sigma_mnu(Fc, I_LCDMMnuW0Wa, iM2)
    results.append((label, s1, s2))

print(f'\n3-bar LSST outlook, A_L marg, chain prior, mnu_fid={MNU_BASE} eV.\n')
print(f'{"bar":40s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"u95_LCDM":>10s} {"u95_w0wa":>10s} {"R":>6s}')
print('-' * 95)
for label, s1, s2 in results:
    u1 = upper_95(MNU_BASE, s1); u2 = upper_95(MNU_BASE, s2)
    flat = label.replace('\n', ' ')[:40]
    print(f'{flat:40s} {s1:10.4e} {s2:10.4e} {u1:10.4f} {u2:10.4f} {s2/s1:6.2f}')

# Paper-style plot (matches mnu_de/plots/dh_bar.py, lensed_cmb_bar.py etc.)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'mathtext.fontset': 'dejavusans',
})

fig, ax = plt.subplots(figsize=(7.5, 5.0))
xs = np.arange(len(results))
width = 0.5
if SIGMA_AXIS:
    u_max = max(max(s1, s2) for _, s1, s2 in results)
    dy_R, dy_lab = 0.14 * u_max, 0.023 * u_max
    fmt = '{:.3f}'
else:
    u_max = max(MNU_BASE + 2*max(s1, s2) for _, s1, s2 in results)
    dy_R, dy_lab = 0.03, 0.005
    fmt = '{:.2f}'

for x, (label, s_lcdm, s_w0wa) in zip(xs, results):
    if SIGMA_AXIS:
        u_lcdm, u_w0wa = s_lcdm, s_w0wa
    else:
        u_lcdm = upper_95(MNU_BASE, s_lcdm)
        u_w0wa = upper_95(MNU_BASE, s_w0wa)

    ax.bar(x, u_lcdm, width, color=C_LCDM,
           edgecolor='none', zorder=3)
    if u_w0wa > u_lcdm:
        ax.bar(x, u_w0wa - u_lcdm, width, bottom=u_lcdm,
               color=C_W0WA, edgecolor=C_W0WA_EDGE,
               linewidth=1.5, hatch='///', zorder=4)
    ax.bar(x, u_w0wa, width, fill=False, edgecolor=C_W0WA_EDGE,
           linewidth=1.5, zorder=5)

    ytext = min(u_lcdm, 0.5) * 0.5
    ax.text(x, ytext,
            r'$\Lambda$CDM:' + '\n' + fmt.format(u_lcdm),
            ha='center', va='center', fontsize=14,
            color='white', fontweight='bold', zorder=6)

    top = max(u_lcdm, u_w0wa)
    R = s_w0wa / s_lcdm
    ax.text(x, top + dy_R, f'$R = {R:.2f}$',
            ha='center', va='bottom', fontsize=15,
            fontweight='bold', color='black')
    ax.text(x, top + dy_lab,
            r'$\mathbf{w_0 w_a}$: ' + fmt.format(u_w0wa),
            ha='center', va='bottom', fontsize=13, fontweight='bold',
            color=C_W0WA_EDGE)

ax.set_xticks(xs)
ax.set_xticklabels([l for l, _, _ in results], fontsize=14)
if SIGMA_AXIS:
    ax.set_ylabel(r'$\sigma(\sum m_\nu)$ [eV]', fontsize=16)
else:
    ax.set_ylabel(r'$95\%$ CL upper limit on $\sum m_\nu$ [eV]', fontsize=16)
ax.tick_params(axis='y', labelsize=14)
ax.set_ylim(0, u_max * 1.45)
ax.grid(axis='y', alpha=0.3, zorder=0)

legend_elems = [
    Patch(facecolor=C_LCDM, edgecolor='none',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor=C_W0WA, edgecolor=C_W0WA_EDGE, hatch='///',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, fontsize=12, loc='upper left',
          ncol=2, framealpha=0.9)

plt.tight_layout()
tag = f'_{SUFFIX}' if SUFFIX else ''
if SIGMA_AXIS:
    tag += '_sigma'
out_path = os.path.join(PLOT_DIR, f'fig_paper_lsst_3bar{tag}.pdf')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'\nSaved {out_path}')
