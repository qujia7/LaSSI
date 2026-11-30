#!/bin/bash
#SBATCH --account=rrg-rbond-ac
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/jiaqu/lassi_smoke_%j.txt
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

# Run from scratch so all output lands there
WORKDIR=/scratch/jiaqu/lassi_smoke
mkdir -p $WORKDIR
cd $WORKDIR

# Copy input data so the code can write cached files into it
rm -f input 2>/dev/null
if [ ! -d input ]; then
    cp -r /home/jiaqu/LaSSI/input input
fi
export PYTHONPATH=/home/jiaqu/LaSSI:$PYTHONPATH

python3 -c "
from headers import *
from cmb import *
from cmb_lensing_rec import *
from fisher_lsst import *

cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True, PlanckPrior=True, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=3, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=3, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=3, outliers=0.1, derivStepSize=1.)

cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9, lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='cmbs4_test')
cmbLensRec = CMBLensRec(cmb, save=True, nProc=1)
fNk = cmbLensRec.fN_k_mv
print('CMB lensing noise computed')

fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar, nBins=3, nL=10, fsky=0.35, fNk=fNk, magBias=True, nProc=1, save=True)
print('Fisher matrix computed successfully!')
"
