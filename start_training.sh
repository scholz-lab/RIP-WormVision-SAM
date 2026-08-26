#!/usr/bin/env bash
#SBATCH  --job-name training_micro_sam_l
#SBATCH --partition GPU
#SBATCH --time 20:00:00
#SBATCH --mem 175GB
#SBATCH --cpus-per-task 12
#SBATCH --gres=gpu:1

conda activate micro-sam
python worms_pharynx_finetuning.py

