#!/bin/bash
#PBS -N ttgfit2
#PBS -q qamd_cgq
#PBS -l select=1:ncpus=64:host=hpc-cgq-a012
#PBS -l walltime=01:00:00
#PBS -o /home/cuip0001/ttgfit/ttgfit2.out
#PBS -e /home/cuip0001/ttgfit/ttgfit2.err
cd /home/cuip0001/ttgfit
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/cuip0001/software/miniconda3/bin/python3 -u parallel_fit2.py
