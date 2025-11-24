#dataset.py
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pathlib import Path
import json
from scipy import sparse

class MedicalSegmentationDataset(Dataset):
    """
    Dataset loader for medical image segmentation with support for
    multiple masks per image. Supports both standard structure (images/masks)
    and BTCV structure (image/label/imask with dataset.json).
    """
    def __init__(self, data_path, transform=None, max_masks_per_image=1, mode='train'):
        """
        Args:
            data_path: Root directory containing either:
                - images/ and masks/ folders (standard structure)
                - image/, label/, imask/ folders with dataset.json (BTCV structure)
            transform: Augmentation pipeline
            max_masks_per_image: Maximum number of masks to load per image
            mode: One of 'train', 'val', 'test'
        """
        self.data_path = Path(data_path)
        self.transform = transform
        self.max_masks_per_image = max_masks_per_image
        self.mode = mode

        # Check if this is BTCV structure
        self.is_btcv = (self.data_path / 'dataset.json').exists()
        
        if self.is_btcv:
            self._init_btcv()
        else:
            self._init_standard()

    def _init_btcv(self):
        """Initialize for BTCV dataset structure."""
        self.image_dir = self.data_path / 'image'
        self.label_dir = self.data_path / 'label'
        self.imask_dir = self.data_path / 'imask'

        # Load dataset.json
        with open(self.data_path / 'dataset.json', 'r') as f:
            dataset_info = json.load(f)

        # Build image-label mapping from dataset.json
        self.image_files = []
        self.label_mapping = {}
        self.imask_mapping = {}

        for entry in dataset_info.get('training', []):
            img_path = self.image_dir / entry['image'].split('/')[-1]
            label_path = self.label_dir / entry['label'].split('/')[-1]
            imask_path = self.imask_dir / entry['imask'].split('/')[-1]

            if img_path.exists() and label_path.exists():
                img_name = img_path.stem
                self.image_files.append(img_path)
                self.label_mapping[img_name] = label_path
                self.imask_mapping[img_name] = imask_path if imask_path.exists() else None

        print(f"[{self.mode}] Loaded {len(self.image_files)} BTCV images with labels")

    def _init_standard(self):
        """Initialize for standard dataset structure."""
        self.image_dir = self.data_path / 'images'
        self.mask_dir = self.data_path / 'masks'

        self.image_files = sorted(list(self.image_dir.glob('*.png')) +
                                 list(self.image_dir.glob('*.jpg')))

        self.mask_mapping = {}
        for img_file in self.image_files:
            img_name = img_file.stem
            mask_folder = self.mask_dir / img_name

            if mask_folder.exists():
                mask_files = sorted(list(mask_folder.glob('*.png')) +
                                  list(mask_folder.glob('*.jpg')))
                self.mask_mapping[img_name] = mask_files
            else:
                single_mask = self.mask_dir / f"{img_name}.png"
                if single_mask.exists():
                    self.mask_mapping[img_name] = [single_mask]

        self.image_files = [f for f in self.image_files
                           if f.stem in self.mask_mapping]

        print(f"[{self.mode}] Loaded {len(self.image_files)} images with masks")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        img_name = img_file.stem

        # Load image as RGB numpy array (uint8, 0-255)
        image = Image.open(img_file).convert('RGB')
        image = np.array(image)

        if self.is_btcv:
            # Load from BTCV structure (sparse matrix in NPZ files)
            label_path = self.label_mapping[img_name]
            
            # Load NPZ file containing sparse matrix
            label_data = np.load(label_path)
            
            # Reconstruct sparse matrix from NPZ
            # The NPZ contains CSR sparse matrix components
            sparse_matrix = sparse.csr_matrix(
                (label_data['data'], label_data['indices'], label_data['indptr']),
                shape=tuple(label_data['shape'])
            )
            
            # Convert to dense array: shape is (num_classes, num_pixels)
            label_array = sparse_matrix.toarray()  # (num_classes, num_pixels)
            
            # Reshape to (H, W) - assuming square image
            num_classes = label_array.shape[0]
            num_pixels = label_array.shape[1]
            h = w = int(np.sqrt(num_pixels))
            
            # Convert to binary mask (any non-zero class = foreground)
            # Sum across all classes and reshape
            mask = label_array.sum(axis=0).reshape(h, w).astype(np.float32)
            mask = (mask > 0).astype(np.float32)  # Binary mask in [0, 1]
        else:
            # Load from standard structure (PNG/JPG files)
            mask_files = self.mask_mapping[img_name]

            if len(mask_files) > self.max_masks_per_image:
                mask_files = np.random.choice(
                    mask_files,
                    self.max_masks_per_image,
                    replace=False
                ).tolist()

            # For standard structure, use first mask
            mask_file = mask_files[0]
            mask = Image.open(mask_file).convert('L')
            mask = np.array(mask)

            # Normalize mask to [0, 1] range if needed
            if mask.max() > 1:
                mask = mask / 255.0
            
            mask = mask.astype(np.float32)

        # Apply transforms if provided
        if self.transform is not None:
            # Pass raw numpy arrays to transform
            # Image: (H, W, 3) uint8 [0-255]
            # Mask: (H, W) float32 [0-1]
            img_transformed, mask_transformed = self.transform(image.copy(), mask.copy())
        else:
            # Manual conversion when no transform is provided
            # Normalize image to [0, 1] and convert to tensor
            img_transformed = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            # Convert mask to tensor with channel dimension
            mask_transformed = torch.from_numpy(mask).unsqueeze(0).float()

        return {
            'image': img_transformed,
            'masks': [mask_transformed],
            'image_name': img_name
        }


def collate_fn(batch):
    """Custom collation function for batching variable-length mask lists."""
    images = []
    all_masks = []
    names = []

    for item in batch:
        images.append(item['image'])
        all_masks.append(item['masks'][0])
        names.append(item['image_name'])

    images = torch.stack(images)
    masks = torch.stack(all_masks)

    return {
        'images': images,
        'masks': masks,
        'names': names
    }