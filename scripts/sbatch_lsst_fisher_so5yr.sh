#!/bin/bash
#SBATCH --account=rrg-rbond-ac
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=/scratch/jiaqu/lassi_so5yr_%j.txt

# Rebuild the LaSSI LSST Fisher covariance with the SO 5-yr reconstruction
# noise (N0_MV_deproj0_SENS2_mask_16000_5yr.txt), reusing the cached mnu060
# (CMB-S4) derivatives. Gate: rebuilt S4 cov must match the cached cov.
# All new products carry the 'mnu060so5yr' suffix; S4-named files untouched.
#
# Submit:  sbatch /home/jiaqu/LaSSI/scripts/sbatch_lsst_fisher_so5yr.sh

cd $SLURM_SUBMIT_DIR
export DISABLE_MPI=false

module load StdEnv/2023
module load aocl-lapack/5.1
module load openblas
module load gsl
module load openmpi
module load fftw
module load cfitsio
module load python
source /home/jiaqu/.bashrc

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLCONFIGDIR=/scratch/jiaqu/.matplotlib

LASSI_SRC=/home/jiaqu/LaSSI
WORKDIR=/scratch/jiaqu/lassi_so5yr
BASE=lsst_kgs_nBins10_nL50_magbias_outliers0.1
CMBS4DIR=cmb_beam1.0_noise1.0_nu143_nu143_lmin1_lmaxT3000_lmaxP5000_cmbs4

mkdir -p "$WORKDIR"
cd "$WORKDIR"

# Mirror ./input (read-only) and create writable output dirs.
if [ ! -e input ]; then
    ln -s "$LASSI_SRC/input" input
fi
mkdir -p output/fisher output/cov output/dDatadPar output/p2d \
         "output/cmblensrec/$CMBS4DIR" figures

# Seed the S4 (mnu060) caches the driver loads with save=False.
cp -v "$LASSI_SRC/output/cov/${BASE}_mnu060_cov.npy" output/cov/
cp -v "$LASSI_SRC/output/dDatadPar/dDatadPar_${BASE}_mnu060" output/dDatadPar/
cp -v "$LASSI_SRC/output/fisher/lMaxMask_nBins10_nL50_mnu060.npy" output/fisher/
cp -v "$LASSI_SRC/output/fisher/datavec_sizes_nBins10_nL50.npy" output/fisher/
cp -v "$LASSI_SRC/output/cmblensrec/$CMBS4DIR/cmblensrecnoise.txt" \
      "output/cmblensrec/$CMBS4DIR/"

export PYTHONPATH="$LASSI_SRC:${PYTHONPATH:-}"

echo "[so5yr] WORKDIR=$WORKDIR  OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "[so5yr] starting driver ..."
srun -n 1 -u python "$LASSI_SRC/scripts/driver_fisher_lsst_so5yr.py"
rc=$?
echo "[so5yr] driver exit code: $rc"
if [ $rc -ne 0 ]; then
    echo "[so5yr] FAILED (gate or build); nothing published."
    exit $rc
fi

# Publish the SO-named products back to the repo tree (S4 files untouched).
cp -v "output/cov/${BASE}_mnu060so5yr_cov.npy"            "$LASSI_SRC/output/cov/"
cp -v "output/dDatadPar/dDatadPar_${BASE}_mnu060so5yr"    "$LASSI_SRC/output/dDatadPar/"
cp -v "output/fisher/${BASE}_mnu060so5yr_fisherdata_gks.txt"      "$LASSI_SRC/output/fisher/"
cp -v "output/fisher/${BASE}_mnu060so5yr_fisherdata_gs.txt"       "$LASSI_SRC/output/fisher/"
cp -v "output/fisher/${BASE}_mnu060so5yr_fisherdata_gsnonull.txt" "$LASSI_SRC/output/fisher/"
cp -v "output/fisher/lMaxMask_nBins10_nL50_mnu060so5yr.npy"       "$LASSI_SRC/output/fisher/"

# Bar values: first reproduce the S4 numbers (plots diverted to WORKDIR so
# the published mnu060 PDFs stay untouched), then the new SO numbers.
echo; echo "==== fig_paper_alens_marg, SUFFIX=mnu060 (S4 reproduction check) ===="
LSST_FISHER_SUFFIX=mnu060 MNU_DE_PLOT_DIR="$WORKDIR/figures" \
    python "$LASSI_SRC/scripts/fig_paper_alens_marg.py"

echo; echo "==== fig_paper_alens_marg, SUFFIX=mnu060so5yr (SO 5yr) ===="
LSST_FISHER_SUFFIX=mnu060so5yr \
    python "$LASSI_SRC/scripts/fig_paper_alens_marg.py"

echo; echo "==== fig7_from_chains, SUFFIX=mnu060so5yr (SO 5yr) ===="
LSST_FISHER_SUFFIX=mnu060so5yr \
    python "$LASSI_SRC/scripts/fig7_from_chains.py" \
    || echo "[so5yr] WARNING: fig7_from_chains failed (non-fatal)"

echo "[so5yr] all done"
