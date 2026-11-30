#!/bin/bash
#SBATCH --account=rrg-rbond-ac
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/scratch/jiaqu/lassi_lowz_nokk_%j.txt

# Low-z galaxy-bin removal scan for the gg/kg DE-degeneracy question.
# Reads the cached mnu060 LaSSI derivatives + covariance (read-only from
# $HOME repo), writes results/plot to /scratch (compute nodes cannot
# write $HOME). Copy the pdf/npz back manually after the job.
#
# Submit: sbatch /home/jiaqu/LaSSI/scripts/sbatch_lowz_cut_gg_kg.sh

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
export LSST_FISHER_SUFFIX=mnu060
export LOWZ_OUT_DIR=/scratch/jiaqu/lassi_fisher/lowz_cut

srun -n 1 -u python /home/jiaqu/LaSSI/scripts/fig_lowz_cut_nokk.py
rc=$?
echo "[sbatch_lowz_cut_gg_kg] exit code: $rc"
exit $rc
