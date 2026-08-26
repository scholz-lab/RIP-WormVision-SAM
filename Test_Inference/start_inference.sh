#!/usr/bin/env bash
#SBATCH  --job-name 11_53_Inference
#SBATCH --partition GPU
#SBATCH --time 20:00:00
#SBATCH --mem 25GB
#SBATCH --cpus-per-task 12
#SBATCH --gres=gpu:1

conda activate micro-sam
python inference_variant.py

