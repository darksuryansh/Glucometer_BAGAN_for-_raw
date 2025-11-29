#!/usr/bin/env python3
"""
Script to analyze the quality of generated BAGAN samples
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from pathlib import Path

def load_and_analyze_samples():
    """Load generated samples and analyze their quality"""
    
    # Load generated samples
    generated_dir = "generated_samples/class_2"
    if not os.path.exists(generated_dir):
        print(f"Generated samples directory not found: {generated_dir}")
        return
    
    # Load a few generated samples
    generated_files = [f for f in os.listdir(generated_dir) if f.startswith('generated_') and f.endswith('.npy')]
    print(f"Found {len(generated_files)} generated samples")
    
    if len(generated_files) == 0:
        print("No generated samples found!")
        return
    
    # Load original training data for comparison
    try:
        X_train = np.load(os.path.join(generated_dir, "X_train.npy"))
        y_train = np.load(os.path.join(generated_dir, "y_train.npy"))
        print(f"Loaded {len(X_train)} training samples")
        
        # Filter for class 1 (diabetic)
        class_1_mask = y_train == 1
        X_train_class1 = X_train[class_1_mask]
        print(f"Found {len(X_train_class1)} original class 1 samples")
        
    except FileNotFoundError:
        print("Original training data not found in generated_samples directory")
        X_train_class1 = None
    
    # Load and analyze generated samples
    generated_samples = []
    for i, filename in enumerate(generated_files[:10]):  # Load first 10 samples
        filepath = os.path.join(generated_dir, filename)
        sample = np.load(filepath)
        generated_samples.append(sample)
        
        if i == 0:
            print(f"Generated sample shape: {sample.shape}")
            print(f"Generated sample range: [{sample.min():.3f}, {sample.max():.3f}]")
            print(f"Generated sample mean: {sample.mean():.3f}, std: {sample.std():.3f}")
    
    generated_samples = np.array(generated_samples)
    
    # Statistical comparison
    print("\n=== QUALITY ANALYSIS ===")
    
    # 1. Basic statistics
    print(f"Generated samples statistics:")
    print(f"  Shape: {generated_samples.shape}")
    print(f"  Mean: {generated_samples.mean():.3f}")
    print(f"  Std: {generated_samples.std():.3f}")
    print(f"  Min: {generated_samples.min():.3f}")
    print(f"  Max: {generated_samples.max():.3f}")
    
    if X_train_class1 is not None:
        print(f"\nOriginal class 1 samples statistics:")
        print(f"  Shape: {X_train_class1.shape}")
        print(f"  Mean: {X_train_class1.mean():.3f}")
        print(f"  Std: {X_train_class1.std():.3f}")
        print(f"  Min: {X_train_class1.min():.3f}")
        print(f"  Max: {X_train_class1.max():.3f}")
    
    # 2. Channel-wise analysis
    print(f"\nChannel-wise analysis for generated samples:")
    for ch in range(generated_samples.shape[-1]):
        ch_data = generated_samples[:, :, :, ch]
        print(f"  Channel {ch}: mean={ch_data.mean():.3f}, std={ch_data.std():.3f}")
    
    # 3. Visualization
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    fig.suptitle('Generated vs Original Spectrograms (First 3 channels shown)', fontsize=16)
    
    # Show generated samples
    for i in range(3):
        if i < len(generated_samples):
            for ch in range(3):  # Show first 3 channels
                ax = axes[i, ch]
                ax.imshow(generated_samples[i, :, :, ch], cmap='viridis')
                ax.set_title(f'Generated {i+1}, Ch{ch}')
                ax.axis('off')
    
    # Show original samples if available
    if X_train_class1 is not None:
        for i in range(3):
            if i < len(X_train_class1):
                for ch in range(3):  # Show first 3 channels
                    ax = axes[i, ch+3]
                    ax.imshow(X_train_class1[i, :, :, ch], cmap='viridis')
                    ax.set_title(f'Original {i+1}, Ch{ch}')
                    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('generated_vs_original_quality.png', dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved as 'generated_vs_original_quality.png'")
    
    # 4. Diversity analysis
    print("\n=== DIVERSITY ANALYSIS ===")
    diversity_scores = []
    for i in range(len(generated_samples)):
        for j in range(i+1, len(generated_samples)):
            mse = np.mean((generated_samples[i] - generated_samples[j])**2)
            diversity_scores.append(mse)
    
    if diversity_scores:
        avg_diversity = np.mean(diversity_scores)
        print(f"Average pairwise MSE (diversity): {avg_diversity:.3f}")
        
        if avg_diversity < 100:
            print("⚠️  LOW DIVERSITY - Generated samples are too similar (mode collapse)")
        elif avg_diversity > 1000:
            print("✓ HIGH DIVERSITY - Good sample variation")
        else:
            print("✓ MODERATE DIVERSITY - Acceptable sample variation")

def analyze_training_losses():
    """Analyze training losses from CSV file"""
    
    score_file = "res-tmp/class_1_score.csv"
    if not os.path.exists(score_file):
        print(f"Score file not found: {score_file}")
        return
    
    # Load loss data
    df = pd.read_csv(score_file)
    print(f"\n=== TRAINING LOSS ANALYSIS ===")
    print(f"Total epochs trained: {len(df)}")
    
    # Latest losses
    latest = df.iloc[-1]
    print(f"\nLatest losses (epoch {len(df)}):")
    print(f"  Train Generator Loss: {latest['train_gen_loss']:.4f}")
    print(f"  Train Discriminator Loss: {latest['train_disc_loss']:.4f}")
    print(f"  Test Generator Loss: {latest['test_gen_loss']:.4f}")
    print(f"  Test Discriminator Loss: {latest['test_disc_loss']:.4f}")
    
    # Loss trends
    print(f"\nLoss trends (last 10 epochs average):")
    recent = df.tail(10)
    print(f"  Train Generator Loss: {recent['train_gen_loss'].mean():.4f}")
    print(f"  Train Discriminator Loss: {recent['train_disc_loss'].mean():.4f}")
    print(f"  Test Generator Loss: {recent['test_gen_loss'].mean():.4f}")
    print(f"  Test Discriminator Loss: {recent['test_disc_loss'].mean():.4f}")
    
    # Plot losses
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(df['train_gen_loss'], label='Train Generator', alpha=0.7)
    plt.plot(df['test_gen_loss'], label='Test Generator', alpha=0.7)
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(df['train_disc_loss'], label='Train Discriminator', alpha=0.7)
    plt.plot(df['test_disc_loss'], label='Test Discriminator', alpha=0.7)
    plt.title('Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(df['train_gen_loss'] - df['train_disc_loss'], label='Train G-D Loss Diff', alpha=0.7)
    plt.plot(df['test_gen_loss'] - df['test_disc_loss'], label='Test G-D Loss Diff', alpha=0.7)
    plt.title('Generator-Discriminator Loss Difference')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Difference')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    plt.subplot(2, 2, 4)
    # Rolling average for smoother trend
    window = 10
    if len(df) >= window:
        rolling_gen = df['train_gen_loss'].rolling(window=window).mean()
        rolling_disc = df['train_disc_loss'].rolling(window=window).mean()
        plt.plot(rolling_gen, label=f'Generator ({window}-epoch avg)', alpha=0.8)
        plt.plot(rolling_disc, label=f'Discriminator ({window}-epoch avg)', alpha=0.8)
    plt.title('Smoothed Loss Trends')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_loss_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\nLoss analysis plot saved as 'training_loss_analysis.png'")
    
    # Diagnose issues
    print(f"\n=== TRAINING DIAGNOSIS ===")
    
    # Check for common issues
    gen_loss = df['train_gen_loss'].iloc[-10:].mean()
    disc_loss = df['train_disc_loss'].iloc[-10:].mean()
    
    if gen_loss > 2.0:
        print("⚠️  HIGH GENERATOR LOSS - Generator struggling to fool discriminator")
    
    if disc_loss > 2.0:
        print("⚠️  HIGH DISCRIMINATOR LOSS - Discriminator struggling to classify")
    
    if abs(gen_loss - disc_loss) > 0.5:
        if gen_loss > disc_loss:
            print("⚠️  GENERATOR LOSING - Discriminator too strong")
        else:
            print("⚠️  DISCRIMINATOR LOSING - Generator too strong")
    else:
        print("✓ BALANCED TRAINING - Losses are reasonably balanced")
    
    # Check convergence
    recent_var = df['train_gen_loss'].tail(20).var()
    if recent_var < 0.001:
        print("✓ CONVERGED - Loss variance is low")
    else:
        print("⚠️  NOT CONVERGED - Loss still varying significantly")

if __name__ == "__main__":
    print("=== BAGAN QUALITY ANALYSIS ===")
    analyze_training_losses()
    load_and_analyze_samples()
    print("\nAnalysis complete!")
