# Large-Scale Structure Information

This Fisher code produces forecasts for the LSST 3x2 point functions analysis, or the LSSTxCMB S4 and LSSTxSO 6x2 point functions analyses.
It computes the auto and cross correlations of galaxy number density, galaxy shear and CMB lensing convergence.

Please cite https://arxiv.org/abs/2007.12795 if you use this code in a publication.

## Python 3

The code runs under Python 3; it was ported from the original Python 2 version (https://github.com/EmmanuelSchaan/LaSSI).
It has been tested with Python 3.11.5, numpy 1.26.4, scipy 1.15.2, matplotlib 3.10.1, astropy 6.1.7, pathos 0.3.3, vegas 6.4.1 and classylss 0.3.1.
numpy 2.x has not been tested.

## Installation

```
git clone git@github.com:qujia7/LaSSI.git
cd LaSSI
pip install -r requirements.txt
```

Dependencies:
- pathos for multiprocessing (https://pypi.org/project/pathos/)
- classylss for the cosmology (https://classylss.readthedocs.io/en/stable/). `pip install classylss` compiles CLASS from source, so it needs a C compiler, Cython and numpy installed first.
- vegas, the Monte Carlo library used for the CMB lensing noise calculations (https://pypi.org/project/vegas)
- A LaTeX installation for the figures: `headers.py` sets `rc('text', usetex=True)` and the CMU serif font. Without LaTeX, set `usetex=False` in `headers.py`; a missing CMU serif font only produces a warning.

On an Alliance (Compute Canada) cluster such as Trillium, the tested environment is:

```
module load StdEnv/2023 aocl-lapack/5.1 openblas gsl openmpi fftw cfitsio python
pip install --user -r requirements.txt
```

## Running

Run the drivers from the repository root, since input and output paths are relative (`./input`, `./output`, `./figures`):

```
python driver_fisher_lsst.py
```

The `output/` and `figures/` directories are created automatically.
The default forecast uses 10 tomographic bins and 50 multipole bins (`nBins = 10`, `nL = 50`); for a quick test, set `nBins = 3` and `nL = 10` at the top of `driver_fisher_lsst.py`.
The flag `saveFisher = True` (default) computes the power spectra, covariance, derivatives and Fisher matrices and saves them to `./output`; once this has run, `saveFisher = False` reloads them instead of recomputing.
With `save=False`, `FisherLsst` only reloads and fails if `./output` holds no files from a previous run, so the other drivers need `save=True` on their first run.
The CMB lensing noise (`CMBLensRec`) is computed on the first run and cached automatically.
Uncomment any plotting call you like to generate the plots.
On a machine without a display, set `MPLBACKEND=Agg`.
In a batch job on a cluster where `$HOME` is read-only from the compute nodes (e.g. Trillium), point the matplotlib caches to a writable directory, otherwise the first TeX-rendered figure fails with a `PermissionError`:

```
export MPLCONFIGDIR=$SCRATCH/mpl_config XDG_CACHE_HOME=$SCRATCH/cache
mkdir -p $MPLCONFIGDIR $XDG_CACHE_HOME
```

Other drivers:
- `driver_debug_fisher_lsst.py`: debugging version of the main forecast.
- `driver_derivative_convergence_fisher_lsst.py`: convergence of the numerical derivatives with step size.
- `driver_lensing_kernel_nulling.py`: lensing kernel nulling.

## Analysis scripts

`scripts/` contains the scripts used for the neutrino mass, dark energy and lensing amplitude forecasts (Planck/SO/CMB-S4 priors, figure reproduction, SLURM batch files).
Several of them read MCMC chains or cached Fisher matrices from paths set at the top of each script (default `/scratch/jiaqu/...`, overridable through `LASSI_FISHER_OUT` where available); edit these paths before running them elsewhere.
The chain-based scripts also need `getdist` and `camb`.

## Contact

Original code: Emmanuel Schaan (eschaan@lbl.gov).
