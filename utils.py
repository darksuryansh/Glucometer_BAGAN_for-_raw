"""
(C) Copyright IBM Corporation 2018

All rights reserved. This program and the accompanying materials
are made available under the terms of the Eclipse Public License v1.0
which accompanies this distribution, and is available at
http://www.eclipse.org/legal/epl-v10.html
"""

import numpy as np
from PIL import Image


def save_image_array(img_array, fname):
    # Handle different dimensionalities
    if len(img_array.shape) == 5:  # (groups, batch, height, width, channels)
        # Reshape 5D to 4D by flattening the first two dimensions
        groups, batch_per_group, height, width, channels = img_array.shape
        total_batch = groups * batch_per_group
        img_array_reshaped = img_array.reshape(total_batch, height, width, channels)
        
        # Create a grid layout
        grid_size = int(np.ceil(np.sqrt(total_batch)))
        img_rows = grid_size
        img_cols = grid_size
        
        # Create output image
        img = np.full([channels, height * img_rows, width * img_cols], 0.0)
        
        for i in range(total_batch):
            r = i // img_cols
            c = i % img_cols
            if r < img_rows and c < img_cols:
                img[:,
                (height * r): (height * (r + 1)),
                (width * c): (width * (c + 1))
                ] = img_array_reshaped[i].transpose(2, 0, 1)  # Change from HWC to CHW
        
        img = (img * 127.5 + 127.5).astype(np.uint8)
        
        # Handle different channel counts for PIL compatibility
        if (img.shape[0] == 1):
            img = img[0]
            Image.fromarray(img, mode='L').save(fname)
        elif (img.shape[0] == 3):
            img = np.rollaxis(img, 0, 3)
            Image.fromarray(img, mode='RGB').save(fname)
        elif (img.shape[0] == 4):
            img = np.rollaxis(img, 0, 3)
            Image.fromarray(img, mode='RGBA').save(fname)
        else:
            # For channels > 4 (like 6-channel spectrograms), save as grayscale using first channel
            img_gray = img[0]
            Image.fromarray(img_gray, mode='L').save(fname)
        
    elif len(img_array.shape) == 4:  # (batch, height, width, channels)
        batch_size = img_array.shape[0]
        height = img_array.shape[1] 
        width = img_array.shape[2]
        channels = img_array.shape[3]
        
        # Create a grid layout
        grid_size = int(np.ceil(np.sqrt(batch_size)))
        img_rows = grid_size
        img_cols = grid_size
        
        # Create output image
        img = np.full([channels, height * img_rows, width * img_cols], 0.0)
        
        for i in range(batch_size):
            r = i // img_cols
            c = i % img_cols
            if r < img_rows and c < img_cols:
                img[:,
                (height * r): (height * (r + 1)),
                (width * c): (width * (c + 1))
                ] = img_array[i].transpose(2, 0, 1)  # Change from HWC to CHW
        
        img = (img * 127.5 + 127.5).astype(np.uint8)
        
        # Handle different channel counts for PIL compatibility
        if (img.shape[0] == 1):
            img = img[0]
            Image.fromarray(img, mode='L').save(fname)
        elif (img.shape[0] == 3):
            img = np.rollaxis(img, 0, 3)
            Image.fromarray(img, mode='RGB').save(fname)
        elif (img.shape[0] == 4):
            img = np.rollaxis(img, 0, 3)
            Image.fromarray(img, mode='RGBA').save(fname)
        else:
            # For channels > 4 (like 6-channel spectrograms), save as grayscale using first channel
            img_gray = img[0]
            Image.fromarray(img_gray, mode='L').save(fname)

    elif len(img_array.shape) == 3:  # Single spectrogram (height, width, channels)
        # For single spectrogram, just save the first channel as grayscale
        img = img_array[:, :, 0]  # Take first channel
        img = (img * 127.5 + 127.5).astype(np.uint8)
        Image.fromarray(img, mode='L').save(fname)
    
    else:
        raise ValueError(f"Unsupported image array shape: {img_array.shape}")

