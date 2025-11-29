# import argparse
# from sklearn.model_selection import train_test_split
# from collections import defaultdict

# import numpy as np

# from optparse import OptionParser


# from batch_generator import BatchGenerator as BatchGenerator
# from balancing_gan import BalancingGAN
# from utils import save_image_array

# import os
# def load_my_spectrograms():
#     # --- Paste your data loading code here ---
#     base_output_dir = 'classified_spectrograms'
#     label_dirs = {
#         0: os.path.join(base_output_dir, 'non_diabetic_0'),
#         1: os.path.join(base_output_dir, 'diabetic_1'),
#         2: os.path.join(base_output_dir, 'high_diabetic_2')
#     }
#     X = []
#     y = []
#     for label, dir_path in label_dirs.items():
#         if not os.path.exists(dir_path):
#             print(f"Warning: Directory not found: {dir_path}. Skipping label {label}.")
#             continue
#         npy_files = [f for f in os.listdir(dir_path) if f.endswith('.npy')]
#         for file_name in npy_files:
#             file_path = os.path.join(dir_path, file_name)
#             try:
#                 spectrogram = np.load(file_path)
#                 if spectrogram.shape == (32, 32, 6):
#                     X.append(spectrogram)
#                     y.append(label)
#                 else:
#                     print(f"Skipping {file_name} due to unexpected shape: {spectrogram.shape}")
#             except Exception as e:
#                 print(f"Error loading {file_name}: {e}")
#     X = np.array(X)
#     y = np.array(y)
    
#     # --- Data Normalization ---
#     # Normalize to [-1, 1] for the GAN
#     X = (X.astype(np.float32) / 127.5) - 1.0
    
#     return X, y

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='Balancing GAN')
#     parser.add_argument('--class_id', dest='class_id', type=int, required=True, help="Minority class to augment")
#     parser.add_argument('--n_samples', dest='n_samples', type=int, required=True, help="Number of samples to generate")
#     parser.add_argument('--epochs', dest='epochs', type=int, default=1000, help="Number of epochs")
#     parser.add_argument('--batch_size', dest='batch_size', type=int, default=32, help="Batch size")
#     args = parser.parse_args()

#     # 1. Load and prepare your data
#     X, y = load_my_spectrograms()
#     print("Data loaded. X shape:", X.shape, "y counts:", np.bincount(y))
    
#     X_train, X_val, y_train, y_val = train_test_split(
#         X, y, test_size=0.2, random_state=10, stratify=y
#     )

#     # 2. Setup Batch Generators
#     bg_train = BatchGenerator(X_train, y_train, args.batch_size)
#     bg_test = BatchGenerator(X_val, y_val, args.batch_size)

#     # Debug: Check what next_batch returns
#     batch_data = next(bg_train.next_batch())
#     print(f"BatchGenerator returns {len(batch_data)} values")
#     print(f"Shapes: {[item.shape if hasattr(item, 'shape') else type(item) for item in batch_data]}")

#     # 3. Initialize and Train the GAN
#     bgan = BalancingGAN(
#         classes=np.unique(y_train),
#         target_class_id=args.class_id,
#         image_shape=[32, 32, 6] # IMPORTANT: channels_last format
#     )
    
#     bgan.train(bg_train, bg_test, epochs=args.epochs)
#     bgan.save_history("./res-tmp", args.class_id)

#     # 4. Generate and Save New Samples
#     print(f"Generating {args.n_samples} new samples for class {args.class_id}...")
#     generated_images = bgan.generate_samples(args.class_id, args.n_samples, bg_train)
    
#     # Create directory to save samples
#     output_dir = f"generated_samples/class_{args.class_id}"
#     os.makedirs(output_dir, exist_ok=True)
    
#     # De-normalize and save as .npy files
#     generated_images = (generated_images + 1.0) * 127.5 
#     for i, img_array in enumerate(generated_images):
#         np.save(os.path.join(output_dir, f"generated_{i}.npy"), img_array.astype(np.uint8))
        
#     print(f"Successfully saved {args.n_samples} samples to {output_dir}")