#!/bin/bash
#SBATCH --account=rrg-rbond-ac
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --output=/scratch/jiaqu/lassi_fig4_%j.txt
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jq247@cam.ac.uk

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

# Run from scratch so all output lands there (not $HOME)
WORKDIR=/scratch/jiaqu/lassi_fig4
mkdir -p $WORKDIR
cd $WORKDIR

# Copy input data so the code can write cached files into it
# Remove stale symlink if present, then copy
rm -f input 2>/dev/null
if [ ! -d input ]; then
    cp -r /home/jiaqu/LaSSI/input input
fi

# Add LaSSI source to PYTHONPATH
export PYTHONPATH=/home/jiaqu/LaSSI:$PYTHONPATH

python3 /home/jiaqu/LaSSI/scripts/run_fig4.py
