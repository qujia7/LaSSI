#!/usr/bin/env python3
"""Build Planck Fisher priors from MCMC chains (mnu_de project) in the
LaSSI parameter basis, as drop-in replacements for Fisher_Planck_CAMB.txt
and Fisher_Planck_CAMB_withAlens.txt.

LaSSI basis (10 params, no Alens):
    [Omega_cdm, Omega_b, A_s_ratio, n_s, h, tau_reio, m_nu, w_0, w_a, Omega_k]
11-param basis (with Alens):
    [Omega_cdm, Omega_b, A_s_ratio, n_s, h, tau_reio, m_nu, w_0, w_a, Omega_k, Alens]

Chain sampled params: {ombh2, omch2, cosmomc_theta, logA, ns, tau, mnu,
[w, wa], [Alens]}. Derived: H0, As. We convert to LaSSI basis via:
    Omega_cdm = omch2 / h^2,    Omega_b = ombh2 / h^2
    h         = H0 / 100
    A_s_ratio = As / 2.105e-9

For w0wa-absent chains we embed the 7-param Fisher in the 10-param basis
with w0, wa fixed via large diagonal priors (and similarly for Omega_k,
which is not sampled in any of these chains).
"""

import os
import numpy as np
from getdist import loadMCSamples

CHAIN_DIR = '/scratch/jiaqu/chains'
OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)

A_S_FID = 2.105e-9
LASSI_10 = ['Omega_cdm', 'Omega_b', 'A_s_ratio', 'n_s', 'h', 'tau_reio',
            'm_nu', 'w_0', 'w_a', 'Omega_k']
LASSI_11 = LASSI_10 + ['Alens']

# Huge diagonal value used to "fix" a parameter that the chain does not
# sample. 1e12 is comfortably larger than any physical Fisher entry.
FIX_DIAG = 1.0e12


def _load(name, burn=0.3):
    path = os.path.join(CHAIN_DIR, name)
    s = loadMCSamples(path, settings={'ignore_rows': burn})
    return s


def _derive_lassi_basis(s, include_w=False, include_alens=False):
    """Return (names, mean, cov) in the LaSSI parameter basis."""
    p = s.getParams()
    ombh2 = p.ombh2
    omch2 = p.omch2
    H0 = p.H0
    As = p.As
    h = H0 / 100.0
    Omega_cdm = omch2 / h**2
    Omega_b = ombh2 / h**2
    A_s_ratio = As / A_S_FID

    # Attach derived arrays to the sample object so addDerived picks them up
    s.addDerived(Omega_cdm, name='Omega_cdm', label=r'\Omega_{cdm}')
    s.addDerived(Omega_b, name='Omega_b', label=r'\Omega_{b}')
    s.addDerived(A_s_ratio, name='A_s_ratio', label=r'A_s/A_{s,fid}')
    s.addDerived(h, name='h', label=r'h')
    s.updateBaseStatistics()

    names = ['Omega_cdm', 'Omega_b', 'A_s_ratio', 'n_s', 'h', 'tau_reio',
            'm_nu']
    # getdist uses these Cobaya names: ns, tau, mnu
    name_map = {'n_s': 'ns', 'tau_reio': 'tau', 'm_nu': 'mnu',
                'Omega_cdm': 'Omega_cdm', 'Omega_b': 'Omega_b',
                'A_s_ratio': 'A_s_ratio', 'h': 'h'}
    if include_w:
        names += ['w_0', 'w_a']
        name_map['w_0'] = 'w'
        name_map['w_a'] = 'wa'
    if include_alens:
        names += ['Alens']
        name_map['Alens'] = 'Alens'

    chain_names = [name_map[n] for n in names]
    mean = np.array([s.mean(cn) for cn in chain_names])
    cov = s.cov(chain_names)
    return names, mean, cov


def _embed_fisher(F_small, names_small, names_full):
    """Embed a small Fisher matrix into a larger parameter space. Missing
    params get a huge diagonal prior (effectively fixed)."""
    n_full = len(names_full)
    F = np.zeros((n_full, n_full))
    for i, name in enumerate(names_full):
        if name in names_small:
            continue
        F[i, i] = FIX_DIAG
    idx = [names_full.index(n) for n in names_small]
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            F[ia, ib] = F_small[a, b]
    return F


def build_chain_fisher(chain_name, include_w, include_alens, target_basis):
    """Load chain, compute covariance in LaSSI basis, invert to Fisher,
    embed in target_basis (LASSI_10 or LASSI_11)."""
    s = _load(chain_name)
    names_small, mean, cov = _derive_lassi_basis(
        s, include_w=include_w, include_alens=include_alens)
    F_small = np.linalg.inv(cov)
    F_full = _embed_fisher(F_small, names_small, target_basis)
    return F_full, mean, names_small


def _write_fisher(F, path, header):
    np.savetxt(path, F, header=header)


def main():
    # Map: (chain_name, include_w, include_alens, out_label, target_basis)
    jobs = [
        ('mnu_cmb_only',    False, False, 'chain_lcdm_mnu',      LASSI_10),
        ('mnude_cmb_only',  True,  False, 'chain_w0wa_mnu',      LASSI_10),
        ('cmb_mnu_Alens',   False, True,  'chain_lcdm_mnu_Alens',LASSI_11),
        ('cmb_mnude_Alens', True,  True,  'chain_w0wa_mnu_Alens',LASSI_11),
    ]

    print(f'{"chain":22s} {"params":8s}  1sigma (LaSSI basis)')
    print('-' * 90)
    for chain, w, aL, label, basis in jobs:
        F, mean, small = build_chain_fisher(chain, w, aL, basis)
        Finv = np.linalg.inv(F)
        sig = np.sqrt(np.diag(Finv))
        # Report the subset actually sampled
        idx = [basis.index(n) for n in small]
        tag = 'w0wa' if w else '----'
        tag += '+AL' if aL else '   '
        sig_str = ' '.join(f'{sig[i]:.2e}' for i in idx[:7])
        print(f'{chain:22s} {tag:8s}  {sig_str}')

        out_path = os.path.join(OUT_DIR, f'Fisher_Planck_chain_{label}.txt')
        header = (
            f'Fisher matrix from chain {chain} (burn-in 30%), LaSSI basis.\n'
            f'Basis: ' + ', '.join(basis) + '.\n'
            f'Non-sampled params get diagonal prior {FIX_DIAG:.0e} '
            f'(effectively fixed).\n'
            f'Includes w0/wa: {w}. Includes Alens: {aL}.')
        _write_fisher(F, out_path, header)
        print(f'  -> {out_path}')

    print('\nDone.')


if __name__ == '__main__':
    main()
