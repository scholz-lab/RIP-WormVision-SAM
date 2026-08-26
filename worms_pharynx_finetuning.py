# Finetuning Segment Anything with `µsam`
# Using Segment Anything for Microscopy to fine-tune a Segment Anything Model (SAM) on C. elegans custom data.

# Importing the libraries
import sys
import warnings
from locale import normalize

warnings.filterwarnings("ignore")

import sys
from PIL import Image
import numpy as np
import tifffile

import os
from glob import glob

import torch

from torch_em.data import MinInstanceSampler
from micro_sam.training import util
import micro_sam.training as sam_training
from natsort import natsorted

import sys

if __name__ == "__main__":


    # Choosing the dataset
    # NOTE: Set 'root_dir' to the path where your data exists.
    root_dir = '/gpfs/soma_fs/home/pyaasa/pharynx'
    dataset_Directory = 'Data_Preperation/Dataset'

    # Setting the paths to the image and segmentation data for training.
    train_data_dir = os.path.join(root_dir, dataset_Directory, "Data")
    segmentation_dir = os.path.join(root_dir, dataset_Directory, "Label")

    # Print the data paths to verify
    print(f"Training data directory: {train_data_dir}")
    print(f"Segmentation directory: {segmentation_dir}")

    # Creating the dataloaders
    image_paths = natsorted(glob(os.path.join(train_data_dir, "*")))
    segmentation_paths = natsorted(glob(os.path.join(segmentation_dir, "*")))

    # Print number of files found in each directory
    print(f"Number of images found: {len(image_paths)}")
    print(f"Number of segmentation masks found: {len(segmentation_paths)}")

    # # Keep only the images that have corresponding segmentation masks.
    # if len(image_paths) == 0 or len(segmentation_paths) == 0:
    #     raise ValueError("No images or segmentation masks found. Please check the directories.")
    #
    # # Note: The masks have the same filenames as the images, so we can match them by basename, but they have extension differeces.
    # # The images have extension .tiff (two 'f's) and the masks have extension .tif (one 'f') files.
    # image_basenames = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}
    # segmentation_basenames = {os.path.splitext(os.path.basename(p))[0]: p for p in segmentation_paths}
    # common_basenames = set(image_basenames.keys()).intersection(set(segmentation_basenames.keys()))
    # image_paths = [image_basenames[bn] for bn in sorted(common_basenames)]
    # segmentation_paths = [segmentation_basenames[bn] for bn in sorted(common_basenames)]
    #
    # # Print the number of matched image-segmentation pairs
    # print(f"Number of matched image-segmentation pairs: {len(image_paths)}")

    # Display some of the filtered image paths
    import pprint as pp
    pp.pprint(image_paths[0:5])  # Print first 5 filtered image paths for brevity
    pp.pprint(segmentation_paths[0:5])  # Print first 5 filtered segmentation paths for brevity

    # Create the dataloaders for training and validation.
    # Here is the documentation: https://github.com/constantinpape/torch-em/blob/main/torch_em/data/datasets/README.md

    # Load images from multiple files in folder via pattern (here: all tif files)
    # NOTE: The images have extension .tiff (two 'f's) and the masks have extension .tif (one 'f') files.
    raw_key, label_key = "*.tif", "*.tif"

    # Calculate the split index for train and val sets (needs the count of segmentation files)
    images = glob(os.path.join(segmentation_dir, label_key))
    num_images = len(glob(os.path.join(segmentation_dir, label_key)))
    if num_images == 0:
        raise RuntimeError(
            f"No segmentation masks found in {segmentation_dir} with pattern '{label_key}'. "
            "Check that the directory and glob pattern match your labeled data."
        )
    if num_images < 2:
        raise ValueError("Need at least two labeled images to create train/validation splits.")

    split_index = int(0.85 * num_images)
    split_index = max(1, min(split_index, num_images - 1))  # ensure both splits stay non-empty


    # img = tifffile.imread(str(image_paths[0]))
    # img_array = np.array(img)
    # print("shape ", img_array.shape)
    # print("type ", img.dtype)

    # split_train = int(0.85 * num_images)
    # split_val = int(0.95 * num_images)

    def _make_roi(start: int, stop: int):
        """Return a ROI tuple with explicit integer bounds for elf RoiWrapper."""
        # return (slice(start, stop), slice(0, None), slice(0, None))  #--old
        return (slice(start, stop))

    train_roi = _make_roi(0, split_index)
    val_roi = _make_roi(split_index, num_images)

    # train_roi = _make_roi(0, split_train)
    # val_roi = _make_roi(split_train, split_val)
    # test_roi = _make_roi(split_val, num_images)


    # The data loader must be a torch data loader that returns `x, y` tensors, where `x` is the image data and `y` are the labels.
    # The labels have to be in a label mask instance segmentation format.
    # i.e. a tensor of the same spatial shape as `x`, with each object mask having its own ID.
    # Important: the ID 0 is reseved for background, and the IDs must be consecutive

    # We use `micro_sam.training.default_sam_loader` for creating a suitable data loader.
    # Here's a quickstart notebook to create your own dataloaders: https://github.com/constantinpape/torch-em/blob/main/notebooks/tutorial_create_dataloaders.ipynb

    batch_size = 1  # 1 # the training batch size
    patch_shape = (1, 512, 512)  #  the size of patches for training

    # NOTE: The dataloader internally takes care of adding label transforms: i.e. used to convert the ground-truth
    # labels to the desired instances for finetuning Segment Anythhing, or, to learn the foreground and distances
    # to the object centers and object boundaries for automatic segmentation.

    # There are cases where our inputs are large and the labeled objects are not evenly distributed across the image.
    # For this we use samplers, which ensure that valid inputs are chosen subjected to the paired labels.
    # The sampler chosen below makes sure that the chosen inputs have atleast one foreground instance, and filters out small objects.
    # NOTE: The choice of 'min_size' value is paired with the same value in 'min_size' filter in 'label_transform'.
    sampler = MinInstanceSampler(min_size=1000)
    train_instance_segmentation = True  # whether to train the segmentation decoder of SAM (True) or only the prompt encoder (False)

    train_loader = sam_training.default_sam_loader(
        raw_paths=train_data_dir,
        raw_key=raw_key,
        label_paths=segmentation_dir,
        label_key=label_key,
        with_segmentation_decoder=train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=batch_size,
        is_seg_dataset=True,
        rois=train_roi,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=sampler,
    )

    val_loader = sam_training.default_sam_loader(
        raw_paths=train_data_dir,
        raw_key=raw_key,
        label_paths=segmentation_dir,
        label_key=label_key,
        with_segmentation_decoder=train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=batch_size,
        is_seg_dataset=True,
        rois=val_roi,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=sampler,
    )

    # All hyperparameters for training.
    n_objects_per_batch = 1  # 5 # the number of objects per batch that will be sampled
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
    # NOTE: Update the number of epochs. More epochs may yield better results but will take longer to train.
    n_epochs = 50  # how long we train (in epochs)

    # The model_type determines which base model is used to initialize the weights that are finetuned.
    # We use vit_t here because it can be trained faster and yields still good results.
    # model_type = "vit_t_lm" # for vit_tiny (smaller model, faster training, lower quality)
    model_type = "vit_l_lm"  # for vit_large (smaller model, faster training, lower quality)
    model_version = "l"

    # The name of the checkpoint. 
    # The checkpoints are stored in './checkpoints/<checkpoint_name>'
    checkpoint_path = "Train_With_Vit_"+model_version+"/vit_"+model_version+".pt"
    checkpoint_name = "samt_"+ str(n_epochs)

    # Run training
    sam_training.train_sam(
        name=checkpoint_name,
        save_root=os.path.join(root_dir, "Train_With_Vit_"+model_version+"/models"),
        model_type=model_type,
        checkpoint_path=checkpoint_path,  # <--- THIS TELLS IT NOT TO DOWNLOAD
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=n_epochs,
        n_objects_per_batch=n_objects_per_batch,
        with_segmentation_decoder=train_instance_segmentation,
        device=device,
        n_sub_iteration=8,  # ADD THIS: Higher = better dendrite detail
    )

    # Finding the path of the best checkpoint after the train is completed
    best_checkpoint = os.path.join(root_dir, "models", "checkpoints", checkpoint_name, "best.pt")

    print(f"Best checkpoint path: {best_checkpoint}")