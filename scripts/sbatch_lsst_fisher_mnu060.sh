#!/bin/bash
#SBATCH --account=rrg-rbond-ac
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=/scratch/jiaqu/lassi_mnu060_%j.txt
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jq247@cam.ac.uk

# Regenerate the LaSSI LSST 3x2pt / 6x2pt Fisher at mnu_fid = 0.06 eV
# (matches the Planck NPIPE / chain-prior anchor). Outputs have
# name='mnu060' suffix so they don't clobber the default mnu_fid=0.1001
# cache. All I/O lands on /scratch to avoid slow $HOME writes.
#
# Submit:
#   sbatch /home/jiaqu/LaSSI/scripts/sbatch_lsst_fisher_mnu060.sh
# Or on a debug node:
#   srun -n 1 -u bash /home/jiaqu/LaSSI/scripts/sbatch_lsst_fisher_mnu060.sh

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
WORKDIR=/scratch/jiaqu/lassi_mnu060
mkdir -p "$WORKDIR"
cd "$WORKDIR"

# Mirror ./input (symlink is fine — read-only).
if [ ! -e input ]; then
    ln -s "$LASSI_SRC/input" input
fi

# Create writable output dirs for LaSSI's caches.
mkdir -p output/fisher output/cov output/dDatadPar output/p2d output/cmblensrec figures

export PYTHONPATH="$LASSI_SRC:$PYTHONPATH"

echo "[sbatch_lsst_fisher_mnu060] WORKDIR=$WORKDIR"
echo "[sbatch_lsst_fisher_mnu060] OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "[sbatch_lsst_fisher_mnu060] starting driver ..."

srun -n 1 -u python "$LASSI_SRC/scripts/driver_fisher_lsst_mnu060.py"
rc=$?
echo "[sbatch_lsst_fisher_mnu060] driver exit code: $rc"

if [ $rc -ne 0 ]; then
    echo "[sbatch_lsst_fisher_mnu060] FAILED"
    exit $rc
fi

# Publish the two Fisher files back to the repo tree so fig7_from_chains.py
# can pick them up with LSST_FISHER_SUFFIX=mnu060.
mkdir -p "$LASSI_SRC/output/fisher"
cp -v \
   output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_gs.txt \
   output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_gks.txt \
   "$LASSI_SRC/output/fisher/"

echo
echo "[sbatch_lsst_fisher_mnu060] Next step:"
echo "  LSST_FISHER_SUFFIX=mnu060 python $LASSI_SRC/scripts/fig7_from_chains.py"
