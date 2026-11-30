#!/usr/bin/env python3
"""Combined low-z cut figure: overlays the with-kk combos
(fig_lowz_cut_gg_kg.py results) and the no-kk combos
(fig_lowz_cut_nokk.py results) in one two-panel plot.
Pure replot from the saved npz files; overwrites
$MNU_DE_PLOT_DIR/lowz_cut_gg_kg_mnu060.pdf.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import matplotlib.pyplot as plt

RES_DIR = os.environ.get('LOWZ_OUT_DIR', '/scratch/jiaqu/lassi_fisher/lowz_cut')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')
MNU_BASE = 0.06
# 'mnu060' = CMB-S4 lensing noise; 'mnu060so5yr' = SO 5-yr noise
SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
# SIGMA_AXIS=1: plot sigma(mnu) directly instead of 0.06 + 2 sigma
SIGMA_AXIS = os.environ.get('SIGMA_AXIS', '').strip().lower() not in ('', '0', 'false')

d_kk = np.load(os.path.join(RES_DIR, f'lowz_cut_results_{SUFFIX}.npz'))
d_nokk = np.load(os.path.join(RES_DIR, f'lowz_cut_nokk_results_{SUFFIX}.npz'))

CURVES = [
    ('3x2pt_gs',   d_kk,   '#3e63d6', 'o-',
     r'LSST 3$\times$2pt ($\gamma\gamma,\gamma g, gg$)'),
    ('3x2pt_kkg',  d_kk,   '#2a9d8f', 'o-',
     r'3$\times$2pt ($\kappa\kappa,\kappa g, gg$)'),
    ('6x2pt',      d_kk,   '#e05a47', 'o-',
     r'LSST 6$\times$2pt'),
    ('kg_gg',      d_nokk, '#2a9d8f', 's--',
     r'$\kappa g + gg$ (no $\kappa\kappa$)'),
    ('5x2pt_nokk', d_nokk, '#e05a47', 's--',
     r'5$\times$2pt (no $\kappa\kappa$)'),
]

plt.rcParams.update({
    'font.size': 13, 'axes.labelsize': 14, 'xtick.labelsize': 12,
    'ytick.labelsize': 12, 'legend.fontsize': 9,
    'font.family': 'sans-serif', 'mathtext.fontset': 'dejavusans',
})
fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.6), sharex=True)
for key, d, color, style, label in CURVES:
    arr = d[key]
    zc = arr[:, 1]
    if SIGMA_AXIS:
        u1 = arr[:, 2]
        u2 = arr[:, 3]
    else:
        u1 = MNU_BASE + 2 * arr[:, 2]
        u2 = MNU_BASE + 2 * arr[:, 3]
    R = arr[:, 3] / arr[:, 2]
    axes[0].plot(zc, u2, style, color=color, label=label)
    axes[0].plot(zc, u1, style, color=color, alpha=0.35)
    axes[1].plot(zc, R, style, color=color, label=label)
if SIGMA_AXIS:
    axes[0].set_ylabel(r'$\sigma(\sum m_\nu)$ [eV]')
else:
    axes[0].set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]')
axes[0].legend()
axes[1].set_xlabel(r'$z_{\rm cut}$ (galaxy bins with $z < z_{\rm cut}$ removed)')
axes[1].set_ylabel(r'$R = \sigma_{w_0 w_a} / \sigma_{\Lambda \rm CDM}$')
axes[1].axhline(1.0, color='gray', lw=0.8)
for ax in axes:
    ax.grid(alpha=0.3, linewidth=0.5)
plt.tight_layout()
fig.subplots_adjust(hspace=0.06)
sigma_tag = '_sigma' if SIGMA_AXIS else ''
out_pdf = os.path.join(PLOT_DIR, f'lowz_cut_gg_kg_{SUFFIX}{sigma_tag}.pdf')
fig.savefig(out_pdf, bbox_inches='tight')
print(f'Saved {out_pdf}')
