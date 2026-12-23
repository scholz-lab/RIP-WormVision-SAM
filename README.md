# RIP-WormVision-SAM
Fine-tuning Micro-SAM for automated segmentation and functional calcium imaging analysis of the RIP neuron in C. elegans.

The pipeline has four steps:

Prepare data: split labelled TIFF stacks into 2D training frames.
Train: fine-tune the Micro-SAM vit_l_lm model on those frames.
Run inference: predict a mask for every frame of a recording.
Analyse: use the masks to extract green and red traces and their ratio (G/R).

# Installation

git clone https://github.com/scholz-lab/RIP-WormVision-SAM.git ~/pharynx
cd ~/pharynx

conda create -n micro-sam -c conda-forge micro_sam natsort
conda activate micro-sam

# Usage
1. Prepare the training data

In Data_Preperation/generate_2d_slice.py, set:
| Variable | Meaning |
|---|---|
| `Exp_name` | Recording name |
| `input_path_data` | Multi-page TIFF with the images |
| `input_path_label` | Multi-page TIFF with the labels, in the same frame order (0 = background) |
| `output_folder_data`, `output_folder_label` | Output folders |
| `frame_start_range` | Number added to each frame index |

2. Train the model
In worms_pharynx_finetuning.py, set root_dir to the project folder.
Place the base weights for vit_l_lm at Train_With_Vit_l/vit_l.pt. This path is relative to the folder that run the script from.
Start training from the project folder:
python worms_pharynx_finetuning.py
#### or, on a SLURM cluster:
sbatch start_training.sh
