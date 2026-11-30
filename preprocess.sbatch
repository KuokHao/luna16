#!/bin/bash
#SBATCH --job-name=luna-prep
#SBATCH --partition=tiger
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=prep_%j.out
#SBATCH --error=prep_%j.err

set -e

source /etc/profile.d/modules.sh
source venv/bin/activate

python mask_annotations.py
python dataset.py
