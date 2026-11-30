"""Extended Cosmo_Cleaner Planck Fisher: 10 params = 6-param LCDM +
{m_nu, w_0, w_a, A_lens}. The first 9 match LaSSI's extended-cosmology
parameter space (sans Omega_k, which is excluded from the bar-plot
subspaces). A_lens is added as the 10th param so we can derive both
'A_lens fixed at 1' (9x9 top-left block) and 'A_lens marginalized'
(Schur complement) prior variants downstream, self-consistently within
the same noise model.

A_lens derivative:
  dC^XY_l / dA_lens |_{A_lens=1} = C^lensed_XY_l - C^unlensed_XY_l
(retrieved from CAMB at the fiducial point only; no extra CAMB calls).

Uses LaSSI's Planck 2018 fiducial and step sizes for every cosmo param.
Evaluated at m_nu = 0.1001 eV, w_0 = -1, w_a = 0.

Output:
  /scratch/jiaqu/lassi_fisher/planck_fisher_compare/fishers_10param_alens.npz

Caveat: CAMB is called with a single massive neutrino species carrying
Sigma m_nu. LaSSI's CLASS setup uses 3-species normal hierarchy summing
to the same total. For CMB T/E spectra the difference is sub-percent.
"""

import os
import sys
import numpy as np

sys.path.insert(0, '/home/jiaqu/Cosmo_Cleaner')
import camb
from camb import model
from cosmo_cleaner.cosmology import Prior, get_PlanckPol_combine


OUT_DIR = '/scratch/jiaqu/lassi_fisher/planck_fisher_compare'
os.makedirs(OUT_DIR, exist_ok=True)


# Use m_nu = 0.06 eV fiducial (the "2-sigma-upper" convention value).
# At m_nu=0.1001 the direct recombination-epoch effect dilutes the pure
# lensing-smoothing signature, weakening the A_lens <-> m_nu degeneracy
# in the Fisher. At 0.06 the lensing-smoothing effect dominates.
FID = dict(
    Omega_cdm=0.26,
    Omega_b=0.049,
    A_s=2.105e-9,
    n_s=0.9665,
    h=0.6766,
    tau=0.0561,
    m_nu=0.06,
    w_0=-1.0,
    w_a=0.0,
)
STEPS = dict(
    Omega_cdm=0.0066,
    Omega_b=0.0018,
    A_s=1.0e-10,
    n_s=0.01,
    h=0.1,
    tau=0.02,
    m_nu=0.02,
    w_0=0.06,
    w_a=0.15,
)
A_S_FID = 2.105e-9
COSMO_ORDER = ['Omega_cdm', 'Omega_b', 'A_s', 'n_s', 'h', 'tau',
               'm_nu', 'w_0', 'w_a']
PARAM_ORDER = COSMO_ORDER + ['A_lens']  # A_lens last
L_MAX = 2500


def build_camb_pars(Omega_cdm, Omega_b, A_s, n_s, h, tau, m_nu, w_0, w_a):
    H0 = 100.0 * h
    ombh2 = Omega_b * h * h
    omch2 = Omega_cdm * h * h
    pars = camb.CAMBparams()
    pars.set_for_lmax(4000)
    pars.set_cosmology(
        H0=H0, ombh2=ombh2, omch2=omch2, omk=0.0,
        mnu=m_nu, tau=tau, nnu=3.046, num_massive_neutrinos=1,
    )
    pars.set_dark_energy(w=w_0, wa=w_a, dark_energy_model='ppf')
    pars.NonLinear = model.NonLinear_both
    pars.InitPower.set_params(ns=n_s, As=A_s)
    return pars


def get_cls_lensed(**kw):
    pars = build_camb_pars(**kw)
    results = camb.get_results(pars)
    cls = results.get_cmb_power_spectra(
        lmax=L_MAX, spectra=['lensed_scalar'],
        CMB_unit='muK', raw_cl=True,
    )['lensed_scalar'].T  # (4, L_MAX+1): TT, EE, BB, TE
    return dict(tt=cls[0], ee=cls[1], te=cls[3])


def get_cls_lensed_and_unlensed(**kw):
    pars = build_camb_pars(**kw)
    results = camb.get_results(pars)
    out = results.get_cmb_power_spectra(
        lmax=L_MAX, spectra=['lensed_scalar', 'unlensed_scalar'],
        CMB_unit='muK', raw_cl=True,
    )
    L = out['lensed_scalar'].T
    U = out['unlensed_scalar'].T
    return dict(tt=L[0], ee=L[1], te=L[3],
                tt_unl=U[0], ee_unl=U[1], te_unl=U[3])


def compute_fisher_B():
    print('[B] fiducial Cls (lensed + unlensed) ...', flush=True)
    fid_full = get_cls_lensed_and_unlensed(**FID)
    fid_cls = dict(tt=fid_full['tt'], ee=fid_full['ee'], te=fid_full['te'])

    df = {}
    for p in COSMO_ORDER:
        step = STEPS[p]
        hi = dict(FID); hi[p] = FID[p] + step
        lo = dict(FID); lo[p] = FID[p] - step
        print(f'[B] d/d{p}  (step={step}) ...', flush=True)
        c_hi = get_cls_lensed(**hi)
        c_lo = get_cls_lensed(**lo)
        for s in ('tt', 'te', 'ee'):
            df[f'{p}_{s}'] = (c_hi[s] - c_lo[s]) / (2.0 * step)

    # A_lens derivative: (C^lensed - C^unlensed) at fiducial (A_lens=1).
    for s in ('tt', 'te', 'ee'):
        df[f'A_lens_{s}'] = fid_full[s] - fid_full[s + '_unl']

    windows = get_PlanckPol_combine()
    F = np.zeros((len(PARAM_ORDER), len(PARAM_ORDER)))
    for i, win in enumerate(windows):
        print(f'[B] window {i+1}/{len(windows)}: '
              f'l=[{win.l_min},{win.l_max}], f_sky={win.f_sky}', flush=True)
        F += win.compute_fisher_from_spectra(fid_cls, df, PARAM_ORDER)

    tau_prior = Prior('tau', 0.01)
    F += tau_prior.get_fisher(PARAM_ORDER)
    return F


def main():
    F_B = compute_fisher_B()
    marg = np.sqrt(np.diag(np.linalg.inv(F_B)))
    cond = 1.0 / np.sqrt(np.diag(F_B))
    print()
    print(f'{"param":<12}{"sigma_marg":>14}{"sigma_cond":>14}')
    for p, sm, sc in zip(PARAM_ORDER, marg, cond):
        print(f'{p:<12}{sm:>14.4e}{sc:>14.4e}')
    print(f'cond(F_B) = {np.linalg.cond(F_B):.3e}')

    # Also report: A_lens-marginalized 9x9 (Schur complement) vs
    # A_lens-fixed 9x9 (top-left block).
    F9_fix  = F_B[:9, :9]
    FAA = F_B[9, 9]
    FAi = F_B[9, :9]
    F9_marg = F9_fix - np.outer(FAi, FAi) / FAA
    print()
    print('A_lens-fixed vs A_lens-marginalized (9-param, marg sigmas):')
    s_fix  = np.sqrt(np.diag(np.linalg.inv(F9_fix)))
    s_marg = np.sqrt(np.diag(np.linalg.inv(F9_marg)))
    for p, a, b in zip(COSMO_ORDER, s_fix, s_marg):
        print(f'  {p:<12}  fix={a:.4e}  marg={b:.4e}  ratio={b/a:.3f}')

    out = os.path.join(OUT_DIR, 'fishers_10param_alens_mnu006.npz')
    np.savez(out,
             F_B=F_B,
             param_names=np.array(PARAM_ORDER),
             fiducial=np.array([FID.get(p, 1.0) for p in PARAM_ORDER]),
             steps=np.array([STEPS.get(p, np.nan) for p in PARAM_ORDER]),
             A_s_fid=A_S_FID)
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
