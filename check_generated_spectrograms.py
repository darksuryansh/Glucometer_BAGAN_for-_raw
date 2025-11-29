import numpy as np
import matplotlib.pyplot as plt
import os

def analyze_generated_spectrograms():
    """Analyze and visualize generated spectrograms from BAGAN"""
    
    # Path to generated samples
    generated_dir = 'generated_samples/class_2'  # Adjust class_id as needed
    
    if not os.path.exists(generated_dir):
        print(f"Directory {generated_dir} not found!")
        return
    
    # Load a few generated samples
    generated_files = [f for f in os.listdir(generated_dir) if f.startswith('generated_') and f.endswith('.npy')]
    
    if not generated_files:
        print("No generated files found!")
        return
    
    print(f"Found {len(generated_files)} generated files")
    
    # Analyze first few samples
    for i, filename in enumerate(generated_files[:3]):
        filepath = os.path.join(generated_dir, filename)
        spectrogram = np.load(filepath)
        
        print(f"\n=== {filename} ===")
        print(f"Shape: {spectrogram.shape}")
        print(f"Data type: {spectrogram.dtype}")
        print(f"Min value: {spectrogram.min():.4f}")
        print(f"Max value: {spectrogram.max():.4f}")
        print(f"Mean value: {spectrogram.mean():.4f}")
        print(f"Std value: {spectrogram.std():.4f}")
        
        # Check if all values are the same (mode collapse)
        unique_values = np.unique(spectrogram)
        print(f"Number of unique values: {len(unique_values)}")
        
        # Visualize each channel
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Generated Spectrogram: {filename}')
        
        for channel in range(6):
            row = channel // 3
            col = channel % 3
            
            im = axes[row, col].imshow(spectrogram[:, :, channel], 
                                     aspect='auto', origin='lower', cmap='viridis')
            axes[row, col].set_title(f'Channel {channel}')
            axes[row, col].set_xlabel('Time')
            axes[row, col].set_ylabel('Frequency')
            plt.colorbar(im, ax=axes[row, col])
        
        plt.tight_layout()
        plt.savefig(f'analysis_generated_{i}.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        if i >= 2:  # Only show first 3 samples
            break
    
    # Compare with original data from classified_spectrograms directory
    try:
        # Load original spectrograms from the classified_spectrograms directory
        base_output_dir = 'classified_spectrograms'
        label_dirs = {
            0: os.path.join(base_output_dir, 'non_diabetic_0'),
            1: os.path.join(base_output_dir, 'diabetic_1'),
            2: os.path.join(base_output_dir, 'high_diabetic_2')
        }
        
        # Load some original spectrograms for comparison
        original_spectrograms = []
        for label, dir_path in label_dirs.items():
            if os.path.exists(dir_path):
                npy_files = [f for f in os.listdir(dir_path) if f.endswith('.npy')]
                if npy_files and label == 1:  # Focus on class 1 (diabetic) for comparison
                    # Load first few files from class 1
                    for file_name in npy_files[:3]:
                        file_path = os.path.join(dir_path, file_name)
                        try:
                            spectrogram = np.load(file_path)
                            if spectrogram.shape == (32, 32, 6):
                                original_spectrograms.append(spectrogram)
                        except Exception as e:
                            print(f"Error loading {file_name}: {e}")
                    break
        
        if original_spectrograms:
            sample_orig = original_spectrograms[0]
            print(f"\n=== Original Spectrogram from classified_spectrograms ===")
            print(f"Shape: {sample_orig.shape}")
            print(f"Data type: {sample_orig.dtype}")
            print(f"Min value: {sample_orig.min():.4f}")
            print(f"Max value: {sample_orig.max():.4f}")
            print(f"Mean value: {sample_orig.mean():.4f}")
            print(f"Std value: {sample_orig.std():.4f}")
            
            # Check unique values
            unique_values = np.unique(sample_orig)
            print(f"Number of unique values: {len(unique_values)}")
            
            # Visualize original spectrogram
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle('Original Spectrogram from classified_spectrograms/diabetic_1')
            
            for channel in range(6):
                row = channel // 3
                col = channel % 3
                
                im = axes[row, col].imshow(sample_orig[:, :, channel], 
                                         aspect='auto', origin='lower', cmap='viridis')
                axes[row, col].set_title(f'Channel {channel}')
                axes[row, col].set_xlabel('Time')
                axes[row, col].set_ylabel('Frequency')
                plt.colorbar(im, ax=axes[row, col])
            
            plt.tight_layout()
            plt.savefig('analysis_original_classified.png', dpi=150, bbox_inches='tight')
            plt.show()
            
        else:
            print("No original spectrograms found in classified_spectrograms directory")
            
    except Exception as e:
        print(f"Error loading original spectrograms: {e}")
        
    # Also check what's in X_train.npy for comparison
    try:
        X_train_file = np.load(os.path.join(generated_dir, 'X_train.npy'))
        print(f"\n=== X_train.npy from generated_samples ===")
        print(f"Shape: {X_train_file.shape}")
        print(f"Min value: {X_train_file.min():.4f}")
        print(f"Max value: {X_train_file.max():.4f}")
        print(f"Mean value: {X_train_file.mean():.4f}")
        
    except FileNotFoundError:
        print("X_train.npy not found in generated_samples directory")

if __name__ == "__main__":
    analyze_generated_spectrograms()
