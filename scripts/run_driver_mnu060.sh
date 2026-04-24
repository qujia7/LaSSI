#!/bin/bash
# Wrapper to run driver_fisher_lsst_mnu060.py from a scratch working
# directory (debug/compute nodes cannot write under $HOME/LaSSI).
#
# Usage:
#   srun -n 1 -u bash /home/jiaqu/LaSSI/scripts/run_driver_mnu060.sh
#
# After completion, the caches live at:
#   $WORKDIR/output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_{gs,gks}.txt
# Copy/symlink them into /home/jiaqu/LaSSI/output/fisher/ so fig7_from_chains.py
# can load them (see last step below).

set -e

LASSI_SRC=/home/jiaqu/LaSSI
WORKDIR=${LASSI_WORKDIR:-/scratch/jiaqu/lassi_mnu060}

mkdir -p "$WORKDIR"
cd "$WORKDIR"

# Mirror the ./input/ directory the code expects (symlink is fine).
if [ ! -e input ]; then
    ln -s "$LASSI_SRC/input" input
fi

# Create writable output subdirs that LaSSI may touch.
mkdir -p output/fisher output/cov output/dDatadPar output/p2d output/cmblensrec figures

export PYTHONPATH="$LASSI_SRC:$PYTHONPATH"
export MPLCONFIGDIR="$WORKDIR/.mpl_cache"
mkdir -p "$MPLCONFIGDIR"

echo "[run_driver_mnu060] WORKDIR=$WORKDIR"
echo "[run_driver_mnu060] LASSI_SRC=$LASSI_SRC"
python -u "$LASSI_SRC/scripts/driver_fisher_lsst_mnu060.py"

echo
echo "[run_driver_mnu060] Done. To use the new cache from fig7_from_chains.py:"
echo "  mkdir -p $LASSI_SRC/output/fisher"
echo "  cp $WORKDIR/output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_*.txt \\"
echo "      $LASSI_SRC/output/fisher/"
echo "  LSST_FISHER_SUFFIX=mnu060 python $LASSI_SRC/scripts/fig7_from_chains.py"
