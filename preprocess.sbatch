#!/bin/bash
#SBATCH --job-name=luna-prep
#SBATCH --partition=tia-cpu
#SBATCH --account=tia
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=prep_%j.out
#SBATCH --error=prep_%j.err

set -e

source /etc/profile.d/modules.sh
source venv/bin/activate

export XDG_CACHE_HOME=/tia/lab-share/u5619062/LUNA16/.cache
export TORCH_HOME=$XDG_CACHE_HOME/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/matplotlib
export TMPDIR=/tia/lab-share/u5619062/LUNA16/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"

python mask_annotations.py
python dataset.py
