#!/bin/bash
#PBS -N ttgdiag
#PBS -q qamd_cgq
#PBS -l select=1:ncpus=1:host=hpc-cgq-a012
#PBS -l walltime=00:05:00
#PBS -o /home/cuip0001/ttgfit/diag.out
#PBS -e /home/cuip0001/ttgfit/diag.err
echo HOST=$(hostname)
echo "--- /home/cuip0001/ttgfit visible? ---"; ls /home/cuip0001/ttgfit 2>&1 | head -3
echo "--- /data/peiyuan? ---"; ls /data/peiyuan 2>&1 | head -2
echo "--- anaconda modules ---"; module avail 2>&1 | grep -i anaconda
echo "--- load anaconda2025/2025 ---"; module load anaconda2025/2025 2>&1 | head -3; which python; python -c "import numpy,scipy;print(\"ana2025\",numpy.__version__,scipy.__version__)" 2>&1 | head -2
