#!/bin/bash
#SBATCH --job-name=luna-visualize
#SBATCH --partition=tia-a100
#SBATCH --account=tia
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=visualize_%j.out
#SBATCH --error=visualize_%j.err

set -e

source /etc/profile.d/modules.sh
source venv/bin/activate

export XDG_CACHE_HOME=/tia/lab-share/u5619062/LUNA16/.cache
export TORCH_HOME=$XDG_CACHE_HOME/torch
export MPLCONFIGDIR=$XDG_CACHE_HOME/matplotlib
export TMPDIR=/tia/lab-share/u5619062/LUNA16/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
export PYTHONUNBUFFERED=1

# Step 1: Generate per-nodule hit/FP CSVs for any model that doesn't have them yet
# (this also brings SwinUNETR onto the exact same updated evaluation pipeline!).
for m in vnet mednext swinunetr vista3d; do
    if [ ! -f "results/${m}/nodule_hits.csv" ]; then
        echo "=== Running evaluation.py for ${m} to generate nodule_hits.csv ==="
        python evaluation.py --model "${m}"
    else
        echo "=== Found existing results/${m}/nodule_hits.csv ==="
    fi
done

# Step 2: Automatically pick the 6 representative hit/miss/FP cases across all 4 models.
echo "=== Selecting representative qualitative cases ==="
python select_cases.py

# Step 3: Render 64x64 mm axial & 3-plane CT slice comparison figures (PDF + PNG).
echo "=== Rendering qualitative CT slice figures ==="
python visualize_predictions.py "$@"
