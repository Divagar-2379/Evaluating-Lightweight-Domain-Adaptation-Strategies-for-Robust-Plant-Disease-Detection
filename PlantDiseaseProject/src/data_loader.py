"""
data_loader.py - Dataset loading and split utilities for PlantVillage and PlantDoc.
Part of the Evaluating Lightweight Domain Adaptation Strategies study.
"""

import os
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

def get_dataloaders(source_dir, target_dir, batch_size=32, transform=None):
    """
    Constructs PyTorch dataloaders for both source (PlantVillage) and target (PlantDoc) datasets.
    """
    print(f"Loading Source Domain from: {source_dir}")
    print(f"Loading Target Domain from: {target_dir}")
    
    # Try importing get_transforms to get defaults if transform is None
    try:
        from src.preprocessing import get_transforms
    except ImportError:
        try:
            from preprocessing import get_transforms
        except ImportError:
            get_transforms = None

    if get_transforms is not None:
        standard_transform, adaptation_transform = get_transforms()
    else:
        standard_transform, adaptation_transform = None, None

    # Handle transform mapping
    if transform is None:
        transforms_dict = {
            'source_train': standard_transform,
            'source_val': standard_transform,
            'source_test': standard_transform,
            'target_adaptation': adaptation_transform,
            'target_test': standard_transform
        }
    elif isinstance(transform, dict):
        transforms_dict = transform
    elif isinstance(transform, tuple) and len(transform) == 2:
        transforms_dict = {
            'source_train': transform[0],
            'source_val': transform[1],
            'source_test': transform[1],
            'target_adaptation': transform[0],
            'target_test': transform[1]
        }
    else:
        transforms_dict = {
            'source_train': transform,
            'source_val': transform,
            'source_test': transform,
            'target_adaptation': transform,
            'target_test': transform
        }

    paths = {
        'source_train': os.path.join(source_dir, 'train'),
        'source_val': os.path.join(source_dir, 'val'),
        'source_test': os.path.join(source_dir, 'test'),
        'target_adaptation': os.path.join(target_dir, 'train'),
        'target_test': os.path.join(target_dir, 'test')
    }

    dataloaders = {}
    for split, path in paths.items():
        if os.path.exists(path):
            split_transform = transforms_dict.get(split)
            dataset = datasets.ImageFolder(root=path, transform=split_transform)
            shuffle = 'train' in split or 'adaptation' in split
            
            # Using num_workers=0 to prevent multiprocessing overhead / compatibility issues
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0,
                pin_memory=True
            )
            dataloaders[split] = dataloader
            print(f"  Created loader for '{split}' with {len(dataset)} samples.")
        else:
            dataloaders[split] = None
            print(f"  Warning: Path '{path}' not found. Loader set to None.")

    return dataloaders
