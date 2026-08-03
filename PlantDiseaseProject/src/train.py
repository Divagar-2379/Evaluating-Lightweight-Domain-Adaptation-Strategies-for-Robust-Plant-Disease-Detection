"""
train.py - MobileNetV2 initialization, training loops, and weight saving routines.
"""

import sys
import os
import ssl
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from torchvision import datasets

# Bypass SSL certificate verification for downloading pretrained weights
ssl._create_default_https_context = ssl._create_unverified_context

# Setup imports robustly
try:
    from src.data_loader import get_dataloaders
    from src.utils import setup_logger
except ImportError:
    try:
        from data_loader import get_dataloaders
        from utils import setup_logger
    except ImportError:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data_loader import get_dataloaders
        from utils import setup_logger

def initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=None):
    """
    Initializes MobileNetV2 with pretrained weights and replaces the classifier head.
    Supports partial unfreezing of the feature extractor.
    """
    # Initialize MobileNetV2 from torchvision
    model = mobilenet_v2(pretrained=True)
    
    # Freeze feature extraction layers
    if freeze_features:
        if unfreeze_from_block is not None:
            for idx, block in enumerate(model.features):
                if idx < unfreeze_from_block:
                    for param in block.parameters():
                        param.requires_grad = False
                else:
                    for param in block.parameters():
                        param.requires_grad = True
        else:
            for param in model.features.parameters():
                param.requires_grad = False
    else:
        for param in model.features.parameters():
            param.requires_grad = True
            
    # Replace final classifier layer
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Trains the model for one epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data)
        total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct.item() / total
    
    return epoch_loss, epoch_acc

def validate_one_epoch(model, dataloader, criterion, device):
    """
    Validates the model for one epoch.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += labels.size(0)
            
    epoch_loss = running_loss / total
    epoch_acc = correct.item() / total
    
    return epoch_loss, epoch_acc

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train baseline MobileNetV2 model on PlantVillage")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--no_freeze", action="store_true", help="Do not freeze feature extractor layers")
    
    args = parser.parse_args()
    
    # Setup directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))
    
    log_dir = os.path.join(project_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "phase3_baseline_train.log")
    
    logger = setup_logger("BaselineTrain", log_file)
    
    logger.info("Initializing baseline model training...")
    logger.info(f"Hyperparameters: Epochs={args.epochs}, Batch Size={args.batch_size}, LR={args.lr}, Weight Decay={args.weight_decay}, Freeze Features={not args.no_freeze}")
    
    # Initialize model
    model = initialize_model(num_classes=8, freeze_features=not args.no_freeze)
    
    # Select device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")
    
    model = model.to(device)
    
    # Load dataloaders
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    logger.info(f"Loading datasets from PV: {source_dir}, PD: {target_dir}")
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size)
    
    train_loader = dataloaders.get("source_train")
    val_loader = dataloaders.get("source_val")
    
    if train_loader is None or val_loader is None:
        logger.error("Failed to load source_train or source_val. Please check dataset directories.")
        sys.exit(1)
        
    criterion = nn.CrossEntropyLoss()
    # Filter parameters to only optimize those that require gradients
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    best_acc = 0.0
    models_dir = os.path.join(project_dir, "models", "baseline")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "baseline_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        
        logger.info(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        logger.info(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best model checkpoint to {model_path} with Val Acc: {best_acc:.4f}")
            
    logger.info("Training completed successfully!")
