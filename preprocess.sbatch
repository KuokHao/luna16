#!/bin/bash
#SBATCH --job-name=luna16-masks
#SBATCH --output=preprocess-%j.out
#SBATCH --error=preprocess-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Replace the next line with the partition your cluster account can use.
#SBATCH --partition=teach

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

source "$HOME/venvs/luna16/bin/activate"
python mask_annotations.py
python dataset.py
