#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source "$SLURM_SUBMIT_DIR/env.sh"
export HF_HUB_OFFLINE=1
cd scripts && python "$(basename "$1")" "${@:2}"
