#!/usr/bin/env python3
"""
Script to run training with configuration from config.py
"""
import os
import sys
import subprocess
from pathlib import Path
from config import ModelConfig, TrainingConfig

def validate_config(train_cfg):
    """Validate configuration before training"""
    data_path = Path(train_cfg.data_path)
    
    if not data_path.exists():
        print(f"❌ Error: Data path does not exist: {train_cfg.data_path}")
        sys.exit(1)
    
    # Check if it's BTCV structure or standard structure
    if not (data_path / 'dataset.json').exists():
        # Standard structure - check for train/val folders
        if not (data_path / 'train').exists() or not (data_path / 'val').exists():
            print(f"❌ Error: Expected 'train' and 'val' folders in {train_cfg.data_path}")
            print(f"   Or a 'dataset.json' file for BTCV format")
            sys.exit(1)
    
    # Check pretrained weights if specified
    if hasattr(train_cfg, 'pretrained_path') and train_cfg.pretrained_path:
        if not Path(train_cfg.pretrained_path).exists():
            print(f"⚠️  Warning: Pretrained path does not exist: {train_cfg.pretrained_path}")
            response = input("Continue without pretrained weights? (y/n): ")
            if response.lower() != 'y':
                sys.exit(1)
    
    print("✓ Configuration validated")

def main():
    # Get configurations from config.py
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    # Validate before running
    validate_config(train_cfg)
    
    # Build the command with all parameters from config
    cmd = [
        'python', 'train.py',
        f'--data_path={train_cfg.data_path}',
        f'--batch_size={train_cfg.batch_size}',
        f'--epochs={train_cfg.num_epochs}',
        f'--lr={train_cfg.learning_rate}',
        f'--img_size={model_cfg.img_size}',
        f'--inter_num={model_cfg.inter_num}'
    ]
    
    # Add wandb flag if configured
    if hasattr(train_cfg, 'use_wandb') and train_cfg.use_wandb:
        cmd.append('--use_wandb')
    
    # Add pretrained path if specified in config
    if hasattr(train_cfg, 'pretrained_path') and train_cfg.pretrained_path:
        pretrained_path = Path(train_cfg.pretrained_path)
        if pretrained_path.exists():
            cmd.append(f'--pretrained_path={train_cfg.pretrained_path}')
    
    # Print the command
    cmd_str = ' '.join(cmd)
    print(f"\n{'='*70}")
    print(f"Running training with the following command:")
    print(f"{'='*70}")
    print(f"{cmd_str}")
    print(f"{'='*70}\n")
    
    # Execute using subprocess (better than os.system)
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✓ Training completed successfully!")
        sys.exit(0)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with exit code: {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()