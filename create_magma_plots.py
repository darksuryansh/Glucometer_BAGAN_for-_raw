#!/usr/bin/env python3
"""
Script to reprocess existing epoch PNG files and create magma colormap versions
with all 6 channels displayed separately.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob
import re
from PIL import Image

def load_existing_epoch_files(res_dir, class_id=None):
    """Load existing epoch PNG files from res-tmp directory"""
    if class_id is not None:
        pattern = f"{res_dir}/*class_{class_id}_epoch_*.png"
        cmp_pattern = f"{res_dir}/cmp_class_{class_id}_epoch_*.png"
        plot_pattern = f"{res_dir}/plot_class_{class_id}_epoch_*.png"
    else:
        pattern = f"{res_dir}/*class_*_epoch_*.png"
        cmp_pattern = f"{res_dir}/cmp_class_*_epoch_*.png"
        plot_pattern = f"{res_dir}/plot_class_*_epoch_*.png"
    
    cmp_files = glob.glob(cmp_pattern)
    plot_files = glob.glob(plot_pattern)
    
    return cmp_files + plot_files

def extract_epoch_and_class_from_filename(filename):
    """Extract epoch number and class ID from filename"""
    basename = os.path.basename(filename)
    
    # Pattern for cmp_class_X_epoch_Y.png or plot_class_X_epoch_Y.png
    match = re.search(r'(cmp_|plot_)?class_(\d+)_epoch_(\d+)\.png', basename)
    if match:
        prefix = match.group(1) or ""
        class_id = int(match.group(2))
        epoch = int(match.group(3))
        return prefix, class_id, epoch
    return None, None, None

def create_magma_visualization_from_generated_data(res_dir, class_id, max_samples_per_class=10):
    """
    Create magma colormap visualizations from generated .npy files
    """
    print(f"Creating magma visualizations for class {class_id} from generated data...")
    
    # Look for generated samples
    generated_dir = f"generated_samples/class_{class_id}"
    if not os.path.exists(generated_dir):
        print(f"Generated samples directory not found: {generated_dir}")
        return
    
    # Load generated samples
    npy_files = glob.glob(f"{generated_dir}/generated_*.npy")
    if not npy_files:
        print(f"No generated .npy files found in {generated_dir}")
        return
    
    # Sort files numerically
    npy_files.sort(key=lambda x: int(re.search(r'generated_(\d+)\.npy', x).group(1)))
    
    # Load a subset of samples
    samples_to_load = min(len(npy_files), max_samples_per_class)
    generated_samples = []
    
    for i in range(samples_to_load):
        sample = np.load(npy_files[i])
        if sample.shape == (32, 32, 6):
            generated_samples.append(sample)
        else:
            print(f"Skipping {npy_files[i]} due to unexpected shape: {sample.shape}")
    
    if not generated_samples:
        print("No valid generated samples found")
        return
    
    generated_samples = np.array(generated_samples)
    print(f"Loaded {len(generated_samples)} generated samples")
    
    # Create the visualization
    save_spectrogram_channels_standalone(
        generated_samples,
        f"{res_dir}/generated_class_{class_id}_magma",
        use_magma=True
    )

def save_spectrogram_channels_standalone(img_array, fname_base, use_magma=True):
    """
    Standalone version of save_spectrogram_channels that works with normalized data
    """
    # Handle different dimensionalities
    if len(img_array.shape) == 4:  # (batch, height, width, channels)
        img_array_reshaped = img_array
        total_batch, height, width, channels = img_array.shape
    else:
        raise ValueError(f"Unsupported image array shape: {img_array.shape}")
    
    # Data should already be in [0, 255] range if loaded from .npy files
    # If it's in [-1, 1] range, denormalize it
    if img_array_reshaped.min() >= -1.1 and img_array_reshaped.max() <= 1.1:
        img_denorm = (img_array_reshaped * 127.5 + 127.5).astype(np.uint8)
    else:
        img_denorm = img_array_reshaped.astype(np.uint8)
    
    grid_size = int(np.ceil(np.sqrt(total_batch)))
    
    # Set up the figure for all 6 channels side by side
    fig, axes = plt.subplots(6, grid_size, figsize=(4*grid_size, 4*6))
    fig.suptitle(f'All 6 Channels - Generated Samples', fontsize=16)
    
    # If only one sample, make axes 2D
    if total_batch == 1 and grid_size == 1:
        axes = axes.reshape(6, 1)
    elif grid_size == 1:
        axes = axes.reshape(6, 1)
    
    cmap = 'magma' if use_magma else 'gray'
    
    for ch in range(channels):
        for i in range(grid_size):
            ax = axes[ch, i] if grid_size > 1 else axes[ch]
            
            if i < total_batch:
                im = ax.imshow(img_denorm[i, :, :, ch], cmap=cmap, vmin=0, vmax=255)
                ax.set_title(f'Sample {i+1}, Ch {ch+1}')
            else:
                ax.axis('off')
            
            ax.set_xticks([])
            ax.set_yticks([])
    
    # Add colorbar
    plt.tight_layout()
    plt.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
    plt.colorbar(im, cax=cbar_ax)
    
    # Save the combined plot
    combined_fname = f"{fname_base}_all_channels.png"
    plt.savefig(combined_fname, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create individual channel plots
    for ch in range(channels):
        fig, axes = plt.subplots(1, grid_size, figsize=(4*grid_size, 4))
        fig.suptitle(f'Channel {ch+1} - Generated Samples', fontsize=14)
        
        # Handle axes for different grid sizes
        if grid_size == 1:
            axes = [axes]
        
        for i in range(grid_size):
            ax = axes[i] if grid_size > 1 else axes[0]
            
            if i < total_batch:
                im = ax.imshow(img_denorm[i, :, :, ch], cmap=cmap, vmin=0, vmax=255)
                ax.set_title(f'Sample {i+1}')
            else:
                ax.axis('off')
            
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Add colorbar for individual channel plot
        plt.tight_layout()
        plt.subplots_adjust(right=0.88)
        cbar_ax = fig.add_axes([0.9, 0.15, 0.03, 0.7])
        plt.colorbar(im, cax=cbar_ax)
        
        # Save individual channel plot
        channel_fname = f"{fname_base}_channel_{ch+1}.png"
        plt.savefig(channel_fname, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Saved combined plot: {combined_fname}")
    print(f"Saved individual channel plots: {fname_base}_channel_1.png to {fname_base}_channel_6.png")

def main():
    parser = argparse.ArgumentParser(description='Create magma colormap visualizations for existing epoch files')
    parser.add_argument('--res_dir', default='./res-tmp', help='Results directory')
    parser.add_argument('--class_id', type=int, default=1, help='Class ID to process')
    parser.add_argument('--max_samples', type=int, default=10, help='Maximum samples per visualization')
    
    args = parser.parse_args()
    
    # Create magma visualizations from generated data
    create_magma_visualization_from_generated_data(args.res_dir, args.class_id, args.max_samples)
    
    print(f"\nMagma colormap visualizations have been created in {args.res_dir}/")
    print("Look for files ending with '_all_channels.png' and '_channel_X.png'")

if __name__ == '__main__':
    main()
