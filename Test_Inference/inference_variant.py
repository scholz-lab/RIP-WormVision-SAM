# Running inference to create pharynx masks using a fine-tuned Segment Anything model

# Importing the libraries
import warnings
warnings.filterwarnings("ignore")

import os
from glob import glob
from typing import Union, Tuple, Optional

import numpy as np
import imageio.v3 as imageio

import torch
from PIL import Image
import argparse
from pathlib import Path
import glob
import re
from skimage.transform import resize
import sys

from micro_sam.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation

from skimage.measure import regionprops, label

from skimage.measure import regionprops

from skimage.measure import regionprops
import numpy as np


def get_gold_standard_mask(prediction_mask):
    """
    Specifically targets the longest, thinnest structure (Gold Standard).
    It rejects 'fat' blobs by penalizing the ratio of width to length.
    """
    labeled_mask = label(prediction_mask)
    props = regionprops(labeled_mask)

    if not props:
        return np.zeros_like(prediction_mask)

    best_label = None
    max_score = -1

    for prop in props:
        # 1. Basic size filter to ignore tiny noise
        if prop.area < 200:
            continue

        # --- THE NEURITE METRICS ---
        # length: how long the object is
        # width: how thick the object is
        length = prop.major_axis_length
        width = prop.minor_axis_length + 1e-6

        # SCORE: We want the LONGEST object that is also THIN.
        # Length / Width is called the 'Aspect Ratio'.
        # A long neurite will have a very high Aspect Ratio.
        # A fat blob (the unnecessary part) will have a low Aspect Ratio.
        aspect_ratio = length / width

        # Total score rewards length and 'thinness'
        score = length * aspect_ratio

        if score > max_score:
            max_score = score
            best_label = prop.label

    # 2. Extract only the winning neurite
    if best_label is not None:
        return (labeled_mask == best_label).astype(np.uint16)
    else:
        return np.zeros_like(prediction_mask)


# Running the automatic instance segmentation (AIS)
def run_automatic_instance_segmentation(
    image: np.ndarray,
    checkpoint_path: Union[os.PathLike ,str],
    model_type: str = "vit_l_lm",
    device: Optional[Union[str, torch.device]] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    **generate_kwargs
):
    """Automatic Instance Segmentation (AIS) by training an additional instance decoder in SAM.

    NOTE: AIS is supported only for `µsam` models.

    Args:
        image: The input image.
        checkpoint_path: The path to stored checkpoints.
        model_type: The choice of the `µsam` model.
        device: The device to run the model inference.
        tile_shape: The tile shape for tiling-based segmentation.
        halo: The overlap shape on each side per tile for stitching the segmented tiles.

    Returns:
        The instance segmentation.
    """
    # --- DEBUG PRINT ---
    print(f"DEBUG: Active kwargs: {generate_kwargs}")
    # Step 1: Get the 'predictor' and 'segmenter' to perform automatic instance segmentation.
    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type,  # choice of the Segment Anything model
        checkpoint=checkpoint_path,  # overwrite to pass your own finetuned model.
        device=device,  # the device to run the model inference.
        is_tiled=(tile_shape is not None),  # whether to run automatic segmentation.
    )

    # Step 2: Get the instance segmentation for the given image.
    prediction = automatic_instance_segmentation(
        predictor=predictor,  # the predictor for the Segment Anything model.
        segmenter=segmenter,  # the segmenter class responsible for generating predictions.
        input_path=image,  # the filepath to image or the input array for automatic segmentation.
        ndim=2,  # the number of input dimensions.
        tile_shape=tile_shape,  # the tile shape for tiling-based prediction.
        halo=halo,  # the overlap shape for tiling-based prediction.
        **generate_kwargs
    )

    return prediction


def get_Oriented_resample(file_path, frame_num):
    resample_folder_path = Path(file_path)

    resample_files = sorted([f for f in resample_folder_path.iterdir() if f.suffix == ".tiff"])
    pattern = rf"(?<!\d){frame_num:01d}(?!\d)"
    pattern = rf"t0*{frame_num}(?!\d)"
    print(resample_files[0])
    # Find the file
    matching_files = [f for f in resample_files if re.search(pattern, f.name)]
    resample_file = None
    if matching_files:
        resample_file = matching_files[0]
        print("resample file: ", resample_file)

    else:
        print(" not found.")
        return None

    return str(resample_file)

def extract_resolutions(folder_path):
    search_pattern = os.path.join(folder_path, "*.dat")
    dat_files = glob.glob(search_pattern)
    dat_file = dat_files[0]
    resolutions = {'X': 1.0, 'Y': 1.0, 'Z': 1.0}
    with open(dat_file, 'r') as f:
        for line in f:
            if 'resolution:' in line:
                parts = line.split(':')
                axis = parts[0].strip().split(' ')[0]
                value = float(parts[1].strip())
                if axis in resolutions:
                    resolutions[axis] = value
                    print("axis: " , axis, "value: ", value)
    # SCAPE microscope axes are X, Z, Y but SITK expects spacing as (x, y, z).
    # After JoinSeries, the SITK image axes are (x, y, z) where:
    #   x = SCAPE X, y = SCAPE Z, z = SCAPE Y
    # So we swap Y and Z from the raw .dat values.
    spacing = (resolutions['X'], resolutions['Z'], resolutions['Y'])
    print(f"Physical spacing (SITK x, y, z): {spacing}")
    return spacing

#------------------------------------------------------------------------------------------------

def resize_tiff(img,  new_height, new_width):
    # 2. Resize
    # preserve_range=True: Keeps your 0-65535 or 0-255 values (crucial for SAM)
    # anti_aliasing=True: Prevents thin neurites from vanishing during downsampling
    img_resized = resize(
        img,
        (new_height, new_width),
        order=1,  # Bilinear interpolation (best balance for microscopy)
        preserve_range=True,
        anti_aliasing=True
    )

    # 3. Convert back to original dtype (e.g., uint16)
    img_resized = img_resized.astype(img.dtype)
    return img_resized

if __name__ == "__main__":
    Exp_name = "10-36"
    model_version = "l"
    resample_folder_path = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/resample/Orientation/C_oriented_resample/"
    #resample_folder_path = "/gpfs/soma_fs/home/pyaasa/Image_Registration_3D/Resize_Image/"
    resolution_path = "/gpfs/soma_fs/scratch/alvarez/Analysis/RIP/INF559/20251009-10-52Expnt001/tiff_files"
    output_root_dir = f'/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001'

    # Inference parameters:
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
    model_type = "vit_"+model_version+"_lm" # for vit_tiny (smaller model, faster training, lower quality)

    segmentation_mode = "ais"  # available choices for automatic segmentation modes are 'amg' / 'ais' / 'apg'.

    # Create a folder to store the labeled images (predictions)
    labels_dir = os.path.join(output_root_dir, f"{Exp_name}_predicted_labels_"+model_version)
    os.makedirs(labels_dir, exist_ok=True)
    print(f"Labels directory created at: {labels_dir}")

    for i in range(1, 510):
        resample_file = get_Oriented_resample(resample_folder_path, i)

        if resample_file is not None:
            img = imageio.imread(resample_file)
            original_h, original_w = img.shape[:2]
            print(f"original height {original_h} width {original_w}")
            resolution = extract_resolutions(resolution_path)
            new_height = (original_h * resolution[2]) / 0.5
            img = resize_tiff(img, new_height, original_w)
            # Read the current frame as a numpy array (convert to float for math)
            image = np.array(img).astype(np.float32)
            print("reshape", image.shape)

            if segmentation_mode == "ais":  # AIS parameters
                generate_kwargs = {
                    # good combination
                    # "boundary_distance_threshold": 0.15, # Lower = Longer/Larger mask
                    # # 2. THE SENSITIVITY (Sees the dim tips)
                    # "foreground_threshold": 0.25,        # Lower = Sees dimmer pixels
                    # # 3. THE PRECISION (Stops it from rounding off the tips)
                    # "foreground_smoothing": 0.0,         # 0.0 = Keeps the thin dendrite sharp
                    # # 4. THE SEED (Detects the center of the dendrite)
                    # "center_distance_threshold": 0.3,
                    # # 5. THE CLEANUP (Kills the tiny noise)
                    # "min_size": 300,                    # <--- ADDED THIS.
                    #                                      # Anything smaller than 1000px is deleted.
                    #                                      # (Adjust to 500 if your neurons are smaller)
                    #
                    # "distance_smoothing": 0.4,

                    "boundary_distance_threshold": 0.45, # 0.35Lower = Longer/Larger mask
                    # 2. THE SENSITIVITY (Sees the dim tips)
                    "foreground_threshold": 0.35,        #0.05 Lower = Sees dimmer pixels
                    # 3. THE PRECISION (Stops it from rounding off the tips)
                    "foreground_smoothing": 0.0,         # 0.0 = Keeps the thin dendrite sharp
                    # 4. THE SEED (Detects the center of the dendrite)
                    "center_distance_threshold": 0.5, #0.4
                    # 5. THE CLEANUP (Kills the tiny noise)
                    "min_size": 150, #150
                    "distance_smoothing": 0.5 #0.4
                }

            # NOTE: Choosing the best model checkpoint to start the data annotation
            checkpoint_name = "samt_50"
            model_root_dir = "/gpfs/soma_fs/home/pyaasa/pharynx"
            best_checkpoint = os.path.join(model_root_dir, "Train_With_Vit_" + model_version , "models", "checkpoints", checkpoint_name, "best.pt")
            assert os.path.exists(best_checkpoint), "Please train the model first to run inference on the finetuned model."
            print(f"Best checkpoint path: {best_checkpoint}")

            base_name = os.path.basename("Predicted_frame_" + str(i) + "_" + model_version)

            label_path = os.path.join(labels_dir, f"{os.path.splitext(base_name)[0]}.tiff")
            print(label_path)


            # Predicted instances.
            # NOTE: If you have large images, we recommend using tiling for automatic segmentation.
            # eg. for a training patch size of (512, 512), you can provide the following example combination:
            # 'tile_shape=(384, 384). halo=(64, 64)' for running automatic segmentation over tiles.
            prediction = run_automatic_instance_segmentation(
                image=image,
                checkpoint_path=best_checkpoint,
                model_type=model_type,
                device=device,
                tile_shape= (1024, 1024),# (384, 384),  # optional: for tiling-based segmentation
                halo=(128, 128),  # (64, 64) optional: for tiling-based segmentation
                **generate_kwargs
            )
            #prediction = get_gold_standard_mask(prediction)
            prediction = resize_tiff(prediction, original_h, original_w)

            # Save the predicted labels
            imageio.imwrite(label_path, prediction.astype(np.uint16))
            print(f"Predicted labels saved at: {label_path}")
