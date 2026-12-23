# RIP-WormVision-SAM
Fine-tuning Micro-SAM for automated segmentation and functional calcium imaging analysis of the RIP neuron in C. elegans.

The pipeline has four steps:

Prepare data: split labelled TIFF stacks into 2D training frames.
Train: fine-tune the Micro-SAM vit_l_lm model on those frames.
Run inference: predict a mask for every frame of a recording.
Analyse: use the masks to extract green and red traces and their ratio (G/R).
