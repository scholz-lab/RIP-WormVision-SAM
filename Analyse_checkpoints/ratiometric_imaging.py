import numpy as np
import matplotlib.pyplot as plt
import tifffile as tiff
from pathlib import Path
import matplotlib.ticker as ticker
import re
import os
import sys
from skimage import morphology
from PIL import Image
import matplotlib.pyplot as plt


def get_contour_background_intensity(label_image, color_stack, display=False):
    """
    Calculates average intensity of the 'ring' surrounding labeled objects.
    Optionally displays the contour overlaid on the source image.
    """
    # 1. Binarize
    binary_mask = label_image > 0

    # 2. Sequential Dilations
    footprint = morphology.disk(1)
    dilate1 = morphology.binary_dilation(binary_mask, footprint)
    dilate2 = morphology.binary_dilation(dilate1, footprint)
    dilate3 = morphology.binary_dilation(dilate2, footprint)

    # 3. Create the Contour Mask
    binary_contour = dilate3 ^ dilate2

    # 4. Handle Empty Case (safety check)
    if not np.any(binary_contour):
        return 0.0

    # 5. Get Average Intensity
    contour_pixels = color_stack[binary_contour]
    avg_intensity = np.mean(contour_pixels, axis=0)

    # 6. Optional Visualization
    if display:
        plt.figure(figsize=(10, 10))
        # Show the original image
        plt.imshow(color_stack, cmap='gray' if color_stack.ndim == 2 else None)

        # Create a masked array for the contour to show it in red
        # We set non-contour pixels to 'None' (transparent)
        overlay = np.zeros((*binary_contour.shape, 4))  # RGBA
        overlay[binary_contour] = [1, 0, 0, 0.6]  # Red with 60% opacity

        plt.imshow(overlay)
        plt.title(f"Contour Overlay (Avg Intensity: {avg_intensity})")
        plt.axis('off')
        plt.savefig('contour_check_frame.tiff', dpi=300, bbox_inches='tight')
        plt.show()

    return avg_intensity

def get_file_from_folder(file_path, frame_num, file_type):
    folder_path = Path(file_path)

    tiff_files = sorted([f for f in folder_path.iterdir() if f.suffix == ".tiff"])

    pattern = rf"t0*{frame_num}(?!\d)"
    if file_type=="mask":
        pattern = rf"(?<!\d){frame_num:01d}(?!\d)"
    # Find the file
    matching_files = [f for f in tiff_files if re.search(pattern, f.name)]
    tiff_file = None
    if matching_files:
        tiff_file = matching_files[0]
       # print("file name: ", tiff_file)
        return str(tiff_file)

    else:
        print(" not found.")
        return None

    return str(tiff_file)
#---------------------------------------------------------------------------------------------
def generate_ratio_plot(channel_G, channel_R, title, file_name):

    ratio = channel_G / (channel_R + 0.1)
    scan_rate = 16.92  # FPS
    time_axis = np.arange(total_frames) / scan_rate

    # --- STEP 4: Generate 3-Row Plot ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    # 1. Green Channel Plot
    ax1.plot(time_axis, channel_G, color='#2ca02c', linewidth=1.5, label='Green (Corrected)')
    ax1.fill_between(time_axis, channel_G, color='#2ca02c', alpha=0.1)
    ax1.set_ylabel(f"Intensity {title}")
    ax1.set_title("Corrected Green Channel ($G(t) - P_G$)", fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. Red Channel Plot
    ax2.plot(time_axis, channel_R, color='#d62728', linewidth=1.5, label='Red (Corrected)')
    ax2.fill_between(time_axis, channel_R, color='#d62728', alpha=0.1)
    ax2.set_ylabel(f"Intensity {title}")
    ax2.set_title("Corrected Red Channel", fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)

    # 3. Ratio Plot
    ax3.plot(time_axis, ratio, color='purple', linewidth=2, label='Ratio G/R')
    ax3.set_ylabel(f"Ratio {title}")
    ax3.set_xlabel("Time (seconds)", fontsize=12)
    ax3.set_title("Ratiometric Signal ($\Delta G / \Delta R$)", fontsize=12, fontweight='bold')
    ax3.grid(True, which='both', linestyle='--', alpha=0.4)

    # Formatting the X-axis for all plots (since sharex=True)
    ax3.xaxis.set_major_locator(ticker.MultipleLocator(5.0))
    ax3.xaxis.set_minor_locator(ticker.MultipleLocator(1.0))
    plt.xlim(0, time_axis[-1])

    plt.tight_layout()
    plt.savefig( os.path.join(label_dir, f'{file_name}_{Exp_name}_{start_range}_{end_range}_analysis.png'), dpi=300)
    plt.show()


    # save mean traces

    output_filename = os.path.join(label_dir, f"Mean_traces{Exp_name}_{start_range}_{end_range}.npz")

    # 3. Save all three arrays into ONE numpy file
    np.savez_compressed(
        output_filename,
        g_mean=channel_G,  # Stores G_channel  under the label 'g_mean'
        r_mean=channel_R,  # Stores R_t under the label 'r_mean'
        ratio=ratio  # Stores ratio_t under the label 'ratio'
    )

    print(f"Success! All data saved into one file: {output_filename}")
#----------------------------------------------------------------------------------------------------

def fill_missing_data(channel):
    indices = np.arange(len(channel))
    good_mask = channel > 0  # Assuming 0 is the "missing" marker
    bad_mask = ~good_mask
    # Syntax: np.interp(x_points_to_fill, x_known_points, y_known_values)
    channel[bad_mask] = np.interp(indices[bad_mask], indices[good_mask], channel[good_mask])
    return channel

#---------------------------------------------------------------------------------------------------

# folder_path_R = "/gpfs/soma_fs/home/pyaasa/Image_Registration_3D/Generate_MIP/oriented_EXP_10-36_R_1_800.tiff"
# folder_path_G = "/gpfs/soma_fs/home/pyaasa/Image_Registration_3D/Generate_MIP/oriented_EXP_10-36_G_1_800.tiff"
# # masked_path = "/gpfs/soma_fs/home/pyaasa/pharynx/predicted_labels_l"
# masked_path = "/gpfs/soma_fs/home/pyaasa/pharynx/Analyse_checkpoints/C_label_10-36_range_1_600.tiff"

Exp_name = "10-36"

folder_path_R = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/resample/Orientation/R_oriented_resample/"
folder_path_G = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/resample/Orientation/G_oriented_resample/"
# masked_path = "/gpfs/soma_fs/home/pyaasa/pharynx/predicted_labels_l"
masked_path = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/{Exp_name}_predicted_labels_l"

#for output
label_dir = f"/gpfs/soma_fs/scratch/pyaasa/Registered_data/20251009-{Exp_name}Expnt001/Mean_Traces"
if not os.path.exists(label_dir):
    os.makedirs(label_dir)
# -----------------------------------------------------------------------------------------------

stack_G = []
stack_R = []
stack_mask = []
start_range = 1
end_range = 10
for i in range(start_range, end_range+1):

    mask_file = get_file_from_folder(masked_path, i, "mask")
    R_file = get_file_from_folder(folder_path_R, i, None)
    G_file = get_file_from_folder(folder_path_G, i, None)
    # Load the image
    img = Image.open(mask_file)
    img_array = np.array(img)
    # Check if any pixel is greater than 0
    no_pixels = (img_array == 0).all()
    if no_pixels:
        print(f"frame {i} Contains pixels 0: {no_pixels}")
        img_array = tiff.imread(R_file)
        file_name = f'non_masked_{Exp_name}_frame_{i}.tiff'
        save_path = os.path.join("missed_predicted_file", file_name)
        tiff.imwrite(save_path,  img_array)

    stack_G.append(G_file)
    stack_R.append(R_file)
    stack_mask.append(mask_file)


# mask_stack:  (300, 364, 646)
red_stack = tiff.imread(stack_R) # red_stack:   (300, 364, 646)
green_stack = tiff.imread(stack_G) # green_stack: (300, 364, 646)
# mask_stack = np.stack(mask_array, axis=0)
mask_stack = tiff.imread(stack_mask)
# taking from 0-499
# red_stack = red_stack[:508]
# green_stack = green_stack[:508]
# mask_stack = mask_stack[:508]

# ---------------------------------------------------------
total_frames = mask_stack.__len__()
# prepare binarized stack
# Create empty arrays for the final movie frames
green_binarized_clean = np.zeros_like(green_stack, dtype=np.uint16)
red_binarized_clean = np.zeros_like(red_stack, dtype=np.uint16)
G_t = np.zeros(total_frames)  # Empty arrays to store 20 values
R_t = np.zeros(total_frames)
G_t_P = np.zeros(total_frames)  # Empty arrays to store 20 values
R_t_P = np.zeros(total_frames)
for t in range(total_frames):
    current_mask = mask_stack[t] > 0

    if np.any(current_mask):
        # 1. Isolate ONLY the pixels inside the mask for this frame
        g_pixels = green_stack[t][current_mask]
        r_pixels = red_stack[t][current_mask]

        # 2. Find the 20th percentile of JUST those pixels (Local Background) or use a contour around the mask
        local_P_G = get_contour_background_intensity(mask_stack[t], green_stack[t])
        local_P_R = get_contour_background_intensity(mask_stack[t], red_stack[t])
        # local_P_G = np.percentile(g_pixels, 20)
        # local_P_R = np.percentile(r_pixels, 20)

        # 3. Create the 'Clean' frame: Subtract local background from masked pixels
        # Everything else remains 0 (black)
        g_frame = np.zeros_like(green_stack[t], dtype=np.float32)
        r_frame = np.zeros_like(red_stack[t], dtype=np.float32)

        g_frame[current_mask] = g_pixels - local_P_G
        r_frame[current_mask] = r_pixels - local_P_R

        # 4. Clip negatives to 0 and convert back to image format (uint16)
        green_binarized_clean[t] = np.maximum(g_frame, 0).astype(np.uint16)
        red_binarized_clean[t] = np.maximum(r_frame, 0).astype(np.uint16)

        # average the pixels where the mask was active
        G_t[t] = np.mean(g_frame[current_mask])
        R_t[t] = np.mean(r_frame[current_mask])
        G_t_P[t] = np.percentile(g_frame[current_mask], 95)
        R_t_P[t] = np.percentile(r_frame[current_mask], 95)

# G_corrected = G_t
# R_corrected = R_t
# 1. Identify where data exists and where it is missing
G_t = fill_missing_data(G_t)
R_t = fill_missing_data(R_t)

generate_ratio_plot(G_t, R_t, "Mean", "Mean_Ratio")

#------------------------------------------------------------------------------------------------

# # 4. Save the binarized movies with contour subtraction
tiff.imwrite( os.path.join(label_dir, f'Green_Binarized_{Exp_name}_{start_range}_{end_range}.tiff'), green_binarized_clean)
#tiff.imwrite(f'Red_Binarized_{Exp_name}_{start_range}_{end_range}.tiff', red_binarized_clean)

print("Masked-only movies generated! The background is now perfectly black.")
sys.exit()
#-----------------------------------------------------------------------------------------------------
# Save Ratio movie
# 1. Create a "float" version for math (prevents rounding errors)
G_float = green_binarized_clean.astype(np.float32)
R_float = red_binarized_clean.astype(np.float32)

# 2. Calculate the ratio ONLY where the Red channel is not zero
# We use np.divide with a 'where' condition to avoid dividing by zero
ratio_movie = np.divide(G_float, R_float, out=np.zeros_like(G_float), where=R_float > 0)

# 3. Scaling for Visibility
# Ratios are usually small numbers (like 0.5 to 2.0).
# To see them in a standard movie player, we often multiply by a scale factor.
ratio_movie_scaled = (ratio_movie * 1000).astype(np.uint16)

# 4. Save the Ratio Movie
tiff.imwrite('Ratio_Masked_Movie.tiff', ratio_movie_scaled)



