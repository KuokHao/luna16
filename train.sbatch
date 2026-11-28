#!/bin/bash
#SBATCH --job-name=luna-vnet
#SBATCH --partition=gecko
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err

set -e

source /etc/profile.d/modules.sh
source /etc/profile.d/conda.sh
module load CUDA

source "$HOME/venvs/luna16/bin/activate"
python vnet.py