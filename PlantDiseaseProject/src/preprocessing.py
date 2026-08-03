"""
preprocessing.py - Data augmentation, resizing, and normalization pipelines for source and target domains.
"""

from torchvision import transforms

def get_transforms():
    """
    Returns standard and domain-adapted image transform pipelines.
    """
    # Standard normalization for ImageNet-pretrained backbones
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    standard_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Domain adaptation training transformation (with color jitter, blurs, crop, perspective, etc.)
    adaptation_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return standard_transform, adaptation_transform

