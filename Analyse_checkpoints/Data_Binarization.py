
import numpy as np
import tifffile as tiff # Preferred for scientific TIFFs
from pathlib import Path
import re
import os
import matplotlib.pyplot as plt
import tifffile as tf
import sys


def get_file_from_folder(file_path, frame_num):
    masked_folder_path = Path(file_path)

    masked_files = sorted([f for f in masked_folder_path.iterdir() if f.suffix == ".tiff"])
    pattern = rf"(?<!\d){frame_num:01d}(?!\d)"
    # Find the file
    matching_files = [f for f in masked_files if re.search(pattern, f.name)]
    mask_file = None
    if matching_files:
        mask_file = matching_files[0]
        #print("masked file: ", mask_file)

    else:
        print(" not found.")
        return None

    return str(mask_file)

#--------Main---------------------------------------------------------------------------------

channel = "C"
Exp_name = "10-36"
start_range = 1
end_range = 600
original_frame_path = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/resample/Orientation/{channel}_oriented_resample/"
masked_path =  f"/gpfs/soma_fs/home/pyaasa/pharynx/{Exp_name}_predicted_labels_l/"
tiff_files = [f for f in os.listdir(masked_path)
              if f.lower().endswith(('.tif', '.tiff'))]
total_files = len(tiff_files)
print(f"Total mask TIFF files found: {total_files}")

start_range = 1
end_range = 1200
stack_C = []
for i in range(start_range, end_range+1):
    mask_file = get_file_from_folder(masked_path, i)
    C_file = get_file_from_folder(original_frame_path, i)
    stack_C.append(C_file)

stack = tiff.imread(stack_C)
label_stacks = []
all_binarize_stack = np.zeros((total_files, 1060,1060), dtype=np.float32)
for i in range(start_range-1, end_range):
    # masked path
    original_frame = stack[i]

    mask_file = get_masked_file(masked_path, i+1)
    print(mask_file)

    if mask_file:
        mask_tiff = tiff.imread(mask_file)
        label_stacks.append(mask_tiff)
        # 3. Create a TRUE Binary Mask (0s and 1s only)
        binary_mask = (mask_tiff > 0).astype(np.uint16)
        #print("binary mask: ",np.unique(binary_mask))

        # NumPy handles this efficiently across the entire time dimension
        final_image = original_frame * binary_mask
        all_binarize_stack[i] = final_image

# 2. Stack them into one 3D array (Frames, Height, Width)
labeled_array = np.stack(label_stacks, axis=0)
label_name = channel+"_label_"+Exp_name+"_range_"+str(start_range)+"_"+str(end_range)+".tiff"
tiff.imwrite(label_name, labeled_array.astype(np.uint16))

binary_stack_name = channel+"_binarized_"+Exp_name+"_range_"+str(start_range)+"_"+str(end_range)+".tiff"
stacked_array = np.stack(all_binarize_stack, axis=0)
tiff.imwrite(binary_stack_name, stacked_array.astype(np.uint16))

# 3. Save as a .npy file
#np.save(channel+"_channel_trace.npy", stacked_array)

