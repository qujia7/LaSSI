"""
Compare two Planck TT,TE,EE Fisher matrices in a 6-param LCDM basis:

  A) On-disk matrix shipped with LaSSI
        input/parameters/Fisher_Planck_TT_TE_EE_lowP.txt
     Native parameter order:
       [Omega_cdm, Omega_b, A_s/A_s^fid, n_s, h, tau_reio,
        m_nu, w_0, w_a, Omega_k]
     Marginalize over {m_nu, w_0, w_a, Omega_k} and Jacobian-convert
     A_s/A_s^fid -> A_s.

  B) Fresh computation via cosmo_cleaner.cosmology.get_PlanckPol_combine
     (sum of 3 CMB_Primary windows at Allison+Madhavacheril Planck noise)
     with CAMB derivatives and Prior('tau', 0.01) added to match the
     lowP-driven tau constraint in A.

Both evaluated at the LaSSI Planck-2018 fiducial and step sizes. Note:
  In the paper the first param is called "Omega_m" with fiducial 0.26, but
  LaSSI's code plumbs it into CLASS as 'Omega_cdm' (see parameters_fisher.py
  line 794). So the physical meaning of this parameter is Omega_cdm here.
"""

import os
import sys
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/jiaqu/Cosmo_Cleaner')
import camb
from camb import model
from cosmo_cleaner.cosmology import Prior, get_PlanckPol_combine


REPO_ROOT = '/home/jiaqu/LaSSI'
OUT_DIR = '/scratch/jiaqu/lassi_fisher/planck_fisher_compare'
os.makedirs(OUT_DIR, exist_ok=True)

FISHER_A_PATH = os.path.join(
    REPO_ROOT, 'input/parameters/Fisher_Planck_TT_TE_EE_lowP.txt'
)

FID = dict(
    Omega_cdm=0.26,
    Omega_b=0.049,
    A_s=2.105e-9,
    n_s=0.9665,
    h=0.6766,
    tau=0.0561,
)
STEPS = dict(
    Omega_cdm=0.0066,
    Omega_b=0.0018,
    A_s=1.0e-10,
    n_s=0.01,
    h=0.1,
    tau=0.02,
)
A_S_FID = 2.105e-9
PARAM_ORDER = ['Omega_cdm', 'Omega_b', 'A_s', 'n_s', 'h', 'tau']
L_MAX = 2500


def build_camb_pars(Omega_cdm, Omega_b, A_s, n_s, h, tau):
    H0 = 100.0 * h
    ombh2 = Omega_b * h * h
    omch2 = Omega_cdm * h * h
    pars = camb.CAMBparams()
    pars.set_for_lmax(4000)
    pars.set_cosmology(
        H0=H0, ombh2=ombh2, omch2=omch2, omk=0.0,
        mnu=0.0, tau=tau, nnu=3.046, num_massive_neutrinos=1,
    )
    pars.set_dark_energy(w=-1.0, wa=0.0, dark_energy_model='ppf')
    pars.NonLinear = model.NonLinear_both
    pars.InitPower.set_params(ns=n_s, As=A_s)
    return pars


def get_cls(**kw):
    pars = build_camb_pars(**kw)
    results = camb.get_results(pars)
    cls = results.get_cmb_power_spectra(
        lmax=L_MAX, spectra=['lensed_scalar'],
        CMB_unit='muK', raw_cl=True,
    )['lensed_scalar'].T  # (4, L_MAX+1): TT, EE, BB, TE
    return dict(tt=cls[0], ee=cls[1], te=cls[3])


def compute_fisher_B():
    print('[B] fiducial Cls ...', flush=True)
    fid_cls = get_cls(**FID)

    df = {}
    for p in PARAM_ORDER:
        step = STEPS[p]
        hi = dict(FID); hi[p] = FID[p] + step
        lo = dict(FID); lo[p] = FID[p] - step
        print(f'[B] d/d{p}  (step={step}) ...', flush=True)
        cls_hi = get_cls(**hi)
        cls_lo = get_cls(**lo)
        for s in ('tt', 'te', 'ee'):
            df[f'{p}_{s}'] = (cls_hi[s] - cls_lo[s]) / (2.0 * step)

    windows = get_PlanckPol_combine()
    F = np.zeros((len(PARAM_ORDER), len(PARAM_ORDER)))
    for i, win in enumerate(windows):
        print(f'[B] window {i+1}/{len(windows)}: '
              f'l=[{win.l_min},{win.l_max}], f_sky={win.f_sky}', flush=True)
        F += win.compute_fisher_from_spectra(fid_cls, df, PARAM_ORDER)

    tau_prior = Prior('tau', 0.01)
    F += tau_prior.get_fisher(PARAM_ORDER)
    return F, fid_cls, df


def load_and_project_fisher_A():
    F10 = np.genfromtxt(FISHER_A_PATH)
    cond10 = np.linalg.cond(F10)
    cov10 = np.linalg.inv(F10)
    keep = [0, 1, 2, 3, 4, 5]  # Omega_cdm, Omega_b, As/As^fid, n_s, h, tau
    cov6 = cov10[np.ix_(keep, keep)]
    F6_ratio = np.linalg.inv(cov6)
    cond6 = np.linalg.cond(F6_ratio)

    # Jacobian J[i,j] = d(old_i)/d(new_j) with old = {Omega_cdm, Omega_b,
    # A_s/A_s^fid, n_s, h, tau} and new = {Omega_cdm, Omega_b, A_s, n_s, h, tau}
    J = np.eye(6)
    J[2, 2] = 1.0 / A_S_FID
    F_A = J.T @ F6_ratio @ J
    return F_A, cond10, cond6, J


def sigmas(F):
    cov = np.linalg.inv(F)
    marg = np.sqrt(np.diag(cov))
    cond = 1.0 / np.sqrt(np.diag(F))
    corr = cov / np.outer(marg, marg)
    return marg, cond, corr


def write_summary(F_A, F_B, cond10, cond6, J):
    marg_A, cond_A, corr_A = sigmas(F_A)
    marg_B, cond_B, corr_B = sigmas(F_B)

    lines = []
    lines.append('# Planck Fisher comparison (A: LaSSI on-disk, B: Cosmo_Cleaner)')
    lines.append('#')
    lines.append('# Shared fiducial (LaSSI Planck 2018 baseline):')
    for k in PARAM_ORDER:
        lines.append(f'#   {k} = {FID[k]}')
    lines.append('# Step sizes used for B derivatives:')
    for k in PARAM_ORDER:
        lines.append(f'#   d{k} = {STEPS[k]}')
    lines.append(f'# A_s^fid used in Jacobian for A: {A_S_FID}')
    lines.append(f'# cond(F_A_10x10) = {cond10:.3e}')
    lines.append(f'# cond(F_A_6x6 native) = {cond6:.3e}')
    lines.append(f'# cond(F_A after Jacobian) = {np.linalg.cond(F_A):.3e}')
    lines.append(f'# cond(F_B) = {np.linalg.cond(F_B):.3e}')
    lines.append('# Prior(tau, 0.01) added to B to match lowP tau in A.')
    lines.append('')
    header = (
        f'{"param":<12}{"sigma_A_marg":>16}{"sigma_B_marg":>16}'
        f'{"B/A":>10}{"sigma_A_cond":>16}{"sigma_B_cond":>16}'
    )
    lines.append(header)
    lines.append('-' * len(header))
    for i, p in enumerate(PARAM_ORDER):
        ratio = marg_B[i] / marg_A[i] if marg_A[i] > 0 else float('nan')
        lines.append(
            f'{p:<12}{marg_A[i]:>16.4e}{marg_B[i]:>16.4e}'
            f'{ratio:>10.3f}{cond_A[i]:>16.4e}{cond_B[i]:>16.4e}'
        )
    summary = '\n'.join(lines)
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w') as f:
        f.write(summary + '\n')
    return summary, corr_A, corr_B, marg_A, marg_B


def plot_correlations(corr_A, corr_B):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, C, title in zip(axes, [corr_A, corr_B], ['Corr A (on-disk)', 'Corr B (cosmo_cleaner)']):
        im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(PARAM_ORDER)))
        ax.set_yticks(range(len(PARAM_ORDER)))
        ax.set_xticklabels(PARAM_ORDER, rotation=45, ha='right')
        ax.set_yticklabels(PARAM_ORDER)
        ax.set_title(title)
        for i in range(len(PARAM_ORDER)):
            for j in range(len(PARAM_ORDER)):
                ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center',
                        fontsize=7, color='k')
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'correlation_matrices.png'), dpi=140)
    plt.close(fig)


def plot_fisher_ratio(F_A, F_B):
    with np.errstate(divide='ignore', invalid='ignore'):
        R = np.log10(np.abs(F_B) / np.abs(F_A))
    fig, ax = plt.subplots(figsize=(6, 5))
    vmax = np.nanmax(np.abs(R[np.isfinite(R)]))
    im = ax.imshow(R, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(PARAM_ORDER)))
    ax.set_yticks(range(len(PARAM_ORDER)))
    ax.set_xticklabels(PARAM_ORDER, rotation=45, ha='right')
    ax.set_yticklabels(PARAM_ORDER)
    ax.set_title(r'$\log_{10}\, |F_B / F_A|$')
    for i in range(len(PARAM_ORDER)):
        for j in range(len(PARAM_ORDER)):
            ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center',
                    fontsize=7, color='k')
    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fisher_ratio.png'), dpi=140)
    plt.close(fig)


def main():
    F_A, cond10, cond6, J = load_and_project_fisher_A()
    print(f'[A] cond(10x10)={cond10:.3e}  cond(6x6 native)={cond6:.3e}',
          flush=True)

    F_B, fid_cls, df = compute_fisher_B()

    summary, corr_A, corr_B, marg_A, marg_B = write_summary(
        F_A, F_B, cond10, cond6, J
    )
    plot_correlations(corr_A, corr_B)
    plot_fisher_ratio(F_A, F_B)

    np.savez(
        os.path.join(OUT_DIR, 'fishers_6param.npz'),
        F_A=F_A, F_B=F_B,
        param_names=np.array(PARAM_ORDER),
        fiducial=np.array([FID[p] for p in PARAM_ORDER]),
        steps=np.array([STEPS[p] for p in PARAM_ORDER]),
        A_s_fid=A_S_FID,
    )

    print('\n' + summary + '\n')

    # 10-line interpretive summary
    notes = []
    notes.append('--- interpretation ---')
    within20 = [
        p for i, p in enumerate(PARAM_ORDER)
        if abs(marg_B[i] / marg_A[i] - 1.0) <= 0.2
    ]
    off2x = [
        p for i, p in enumerate(PARAM_ORDER)
        if (marg_B[i] / marg_A[i] >= 2.0) or (marg_B[i] / marg_A[i] <= 0.5)
    ]
    notes.append(f'Agree within 20% in marg sigma: {within20}')
    notes.append(f'Disagree by >=2x in marg sigma: {off2x}')
    notes.append(
        'Tau prior (0.01) contributes 1e4 to F_B[tau,tau]; compare to '
        f'F_A[tau,tau]={F_A[-1, -1]:.3e}, F_B[tau,tau]={F_B[-1, -1]:.3e}.'
    )
    notes.append(
        'If A_s disagrees the most, check A_s^fid Jacobian and the A_s step '
        '(1e-10 is ~5% of fiducial 2.105e-9, so second-order effects small).'
    )
    notes.append(
        f'h step of 0.1 on fid 0.6766 is ~15% — large for a central diff; '
        f'expect numerical-derivative error in F_B[h,*] rows/cols.'
    )
    notes.append(
        f'B uses Allison+Madhavacheril 7-channel Planck noise, f_sky spans '
        f'0.2 (l>=100) and 0.6 (l<100). A is an external Planck 2015 TTTEEE '
        f'+lowP Fisher — noise modeling and foregrounds may differ.'
    )
    notes.append(
        'Correlation-matrix structure mismatches point to parameter-basis or '
        'noise-modeling differences, not just overall normalization.'
    )
    notes.append('Files written to scripts/out/planck_fisher_compare/.')
    print('\n'.join(notes))


if __name__ == '__main__':
    main()
