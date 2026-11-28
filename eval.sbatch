#!/bin/bash
#SBATCH --job-name=luna-vnet-eval
#SBATCH --partition=gecko
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=eval_%j.out
#SBATCH --error=eval_%j.err

set -e

source /etc/profile.d/modules.sh
module load CUDA

source "$HOME/venvs/luna16/bin/activate"

python evaluation.py