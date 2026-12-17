#!/bin/bash
#SBATCH -N 1            # number of nodes
#SBATCH -c 12           # number of cores
#SBATCH --mem=80G       # amount of memory
#SBATCH -G a100:1       # GPU
#SBATCH -t 5-00:00:00     # time in d-hh:mm:ss
#SBATCH -p general      # partition
#SBATCH -q grp_twu02       # QOS
#SBATCH -o logs-iugc/slurm.%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e logs-iugc/slurm.%j.err # file to save job's STDERR (%j = JobId)
#SBATCH --mail-type=ALL # Send an e-mail when a job starts, stops, or fails
#SBATCH --export=NONE   # Purge the job-submitting shell environment

# V-JEPA 2.1 pretraining on IUGC (one A100).
#
# Usage (from the vjepa2/ directory):
#   sbatch pre-train-iugc.sh configs/train_2_1/iugc/vitl16_ppo.yaml      logs-iugc/pretrain_vitl16_ppo.log
#   sbatch pre-train-iugc.sh configs/train_2_1/iugc/vitl16_baseline.yaml logs-iugc/pretrain_vitl16_baseline.log
#
# Resubmitting the same command resumes from <folder>/latest.pth.tar.

module load mamba/latest

# -- psutil (needed by src/utils/monitoring.py) is installed outside the training environment
export PYTHONPATH=/scratch/frafsani/V-Jepa/v21_pydeps
# -- ignore ~/.local: its torch 2.14 shadows the environment's torch 2.12 and its
# triton kernels cannot be compiled here (no Python.h in vjepa_env)
export PYTHONNOUSERSITE=1

PYTHON=/scratch/frafsani/V-Jepa/vjepa_env/bin/python

CONFIG=$1
LOG=$2

# -- iugc/launch.py: app.main with a per-job torch.distributed port (two jobs
# on one node otherwise collide on port 37129)
$PYTHON iugc/launch.py --fname "$CONFIG" >> "$LOG" 2>&1
echo "training exited with code $?"
