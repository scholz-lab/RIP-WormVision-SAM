import os
from PIL import Image
import tifffile
from pathlib import Path
import numpy as np
import sys


def generate_image(frame_data, output_folder, frame_num):
    # 1. Calculate min and max for THIS specific frame
    img_min, img_max = frame_data.min(), frame_data.max()

    # 2. Normalize to 0.0 - 1.0
    if img_max > img_min:
        img_norm = (frame_data - img_min) / (img_max - img_min)
    else:
        img_norm = np.zeros_like(frame_data)

    # 3. Convert to 8-bit (0-255)
    img_8bit = (img_norm * 255).astype(np.uint8)

    # 4. Save the processed frame
    frame_path = os.path.join(output_folder, f"frame_{frame_num:03d}.tif")
    tifffile.imwrite(frame_path, img_8bit)
    print("frame type now ", img_8bit.dtype)
    # img.save(frame_path)
    print(f"Saved: {frame_path}")

def split_tiff_stack(input_path_data, mask_input_path, output_folder_data, output_folder_label, frame_start_range):
    mask_files = tifffile.imread(mask_input_path)
    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder_data):
        os.makedirs(output_folder_data)

    if not os.path.exists(output_folder_label):
        os.makedirs(output_folder_label)

    # Open the multi-page TIFF
    img = Image.open(input_path_data)

    # Iterate through each frame
    for i in range(img.n_frames):
        mask_file = mask_files[i]
        if np.any(mask_file > 0).astype(np.uint16):
            img.seek(i)
            frame_data = np.array(img).astype(np.float32)
            label_data = np.array(mask_file).astype(np.float32)

            i=i+frame_start_range
            generate_image(frame_data, output_folder_data, i)
            generate_image(label_data, output_folder_label, i)

        else:
            print(" frame ", i, "is not labeled")

Exp_name = "11-05"
input_path_data = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/Combined/20251009-{Exp_name}Expnt001_topMIP_dsf20251009-{Exp_name}Expnt001__dsf1_16.92VPS_0to118.2624secs_0.29um_C.tiff"
input_path_label = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/Combined/Label_Top_MIP-{Exp_name}Expnt001.tiff"

output_folder_label = Path("~/pharynx/Data_Preperation/Dataset/Label").expanduser()
output_folder_data = Path("~/pharynx/Data_Preperation/Dataset/Data").expanduser()
print(output_folder_label)
frame_start_range = 2000 #2000- 11-05
split_tiff_stack(input_path_data, input_path_label, str(output_folder_data), str(output_folder_label),frame_start_range)
