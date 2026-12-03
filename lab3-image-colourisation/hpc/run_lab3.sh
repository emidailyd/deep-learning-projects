#!/bin/bash
#SBATCH -p gpu
#SBATCH -n 4
#SBATCH --gres gpu:1
#SBATCH --job-name=lab3_colorization
#SBATCH --output=lab3_%j.log
#SBATCH --time=02:00:00

echo "Starting job on $(hostname) at $(date)"
echo "GPU info:"
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$PWD}"

source "${GPU_ENV:-$HOME/gpu_env}/bin/activate"

python3 lab3_train.py

echo "Done at $(date)"