#!/bin/bash
set -euo pipefail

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

cd /home/jiaqu/LaSSI
python -u scripts/compare_planck_fisher.py
