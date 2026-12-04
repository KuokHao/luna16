#!/bin/bash
#SBATCH --job-name=luna-mednext
#SBATCH --partition=tia-a100
#SBATCH --account=tia
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=mednext_%j.out
#SBATCH --error=mednext_%j.err

set -e

source /etc/profile.d/modules.sh
source venv/bin/activate

export XDG_CACHE_HOME=/tia/lab-share/u5619062/LUNA16/.cache
export TORCH_HOME=$XDG_CACHE_HOME/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/matplotlib
export TMPDIR=/tia/lab-share/u5619062/LUNA16/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
export PYTHONUNBUFFERED=1

python mednext.py "$@"
sbatch --dependency=afterok:"$SLURM_JOB_ID" eval.sbatch --model mednext
