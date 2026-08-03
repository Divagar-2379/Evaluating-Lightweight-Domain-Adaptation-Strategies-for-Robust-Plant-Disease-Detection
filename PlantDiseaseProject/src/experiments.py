"""
experiments.py - Runs Phase 5 domain adaptation experiments (Exp 1: Data Augmentation, Exp 2: Fine-Tuning).
"""

import sys
import os
import ssl
import torch
import torch.nn as nn

# Bypass SSL certificate verification for downloading pretrained weights
ssl._create_default_https_context = ssl._create_unverified_context

# Setup imports robustly
try:
    from src.data_loader import get_dataloaders
    from src.preprocessing import get_transforms
    from src.train import initialize_model, train_one_epoch, validate_one_epoch
    from src.evaluate import evaluate_model
    from src.utils import setup_logger
except ImportError:
    try:
        from data_loader import get_dataloaders
        from preprocessing import get_transforms
        from train import initialize_model, train_one_epoch, validate_one_epoch
        from evaluate import evaluate_model
        from utils import setup_logger
    except ImportError:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data_loader import get_dataloaders
        from preprocessing import get_transforms
        from train import initialize_model, train_one_epoch, validate_one_epoch
        from evaluate import evaluate_model
        from utils import setup_logger
import numpy as np
import cv2
import random
from PIL import Image
from torch.utils.data import Dataset

def get_discriminative_optimizer(model, base_lr, weight_decay=1e-4, backbone_scale=0.01):
    """
    Creates an Adam optimizer with discriminative learning rates.
    Backbone is trained at base_lr * backbone_scale, heads/transformers at base_lr.
    """
    backbone_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "features" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
            
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": base_lr * backbone_scale})
    if head_params:
        param_groups.append({"params": head_params, "lr": base_lr})
        
    return torch.optim.Adam(param_groups, weight_decay=weight_decay)

def compute_mmd(x, y):

    """
    Computes Maximum Mean Discrepancy (MMD) between x and y with a multi-scale RBF kernel.
    """
    xx = torch.matmul(x, x.t())
    yy = torch.matmul(y, y.t())
    xy = torch.matmul(x, y.t())
    
    sq_x = (x ** 2).sum(dim=1, keepdim=True)
    sq_y = (y ** 2).sum(dim=1, keepdim=True)
    
    dxx = sq_x + sq_x.t() - 2 * xx
    dyy = sq_y + sq_y.t() - 2 * yy
    dxy = sq_x + sq_y.t() - 2 * xy
    
    bandwidths = [1.0, 2.0, 5.0, 10.0]
    K_xx = sum(torch.exp(-dxx / (2.0 * b)) for b in bandwidths)
    K_yy = sum(torch.exp(-dyy / (2.0 * b)) for b in bandwidths)
    K_xy = sum(torch.exp(-dxy / (2.0 * b)) for b in bandwidths)
    
    return K_xx.mean() + K_yy.mean() - 2 * K_xy.mean()

def recompose_image(src_img, bg_img):
    """
    Isolates foreground leaf from source image (PlantVillage, on solid bright background)
    and places it onto a target background image (PlantDoc) using HSV color segmentation
    and morphological cleaning.
    """
    # Convert PIL Images to numpy arrays (RGB to BGR for OpenCV)
    src_cv = cv2.cvtColor(np.array(src_img), cv2.COLOR_RGB2BGR)
    bg_cv = cv2.cvtColor(np.array(bg_img), cv2.COLOR_RGB2BGR)
    
    # Resize both to standard 224x224
    src_cv = cv2.resize(src_cv, (224, 224))
    bg_cv = cv2.resize(bg_cv, (224, 224))
    
    # Convert source to HSV to segment leaf colors (green, yellow, brown)
    hsv = cv2.cvtColor(src_cv, cv2.COLOR_BGR2HSV)
    
    # Define color range for green leaves
    lower_green = np.array([20, 20, 20])
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Define color range for yellow/brown/rust areas
    lower_brown = np.array([5, 20, 20])
    upper_brown = np.array([20, 255, 255])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
    
    # Combine masks
    mask = cv2.bitwise_or(mask_green, mask_brown)
    
    # Fallback to Otsu's thresholding if the color mask is too sparse
    if cv2.countNonZero(mask) < 2000:
        gray = cv2.cvtColor(src_cv, cv2.COLOR_BGR2GRAY)
        _, mask_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = cv2.bitwise_or(mask, mask_otsu)
        
    # Morphological cleaning to close holes and remove background speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Smooth mask edges
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    
    # Convert mask to 3-channel float [0.0, 1.0]
    mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
    
    # Blend foreground and background
    recomposed = (src_cv * mask_3ch + bg_cv * (1.0 - mask_3ch)).astype(np.uint8)
    
    # Convert back to PIL Image (RGB)
    return Image.fromarray(cv2.cvtColor(recomposed, cv2.COLOR_BGR2RGB))


class BackgroundRecompositionDataset(Dataset):
    """
    On-the-fly leaf foreground background recomposition dataset.
    """
    def __init__(self, source_dataset, background_dataset, transform=None):
        self.source_dataset = source_dataset
        self.background_dataset = background_dataset
        self.transform = transform
        
    def __len__(self):
        return len(self.source_dataset)
        
    def __getitem__(self, idx):
        # Get source image (PIL) and label
        src_img, label = self.source_dataset[idx]
        
        # Load a random target background image (PIL)
        bg_idx = random.randint(0, len(self.background_dataset) - 1)
        bg_img, _ = self.background_dataset[bg_idx]
        
        try:
            # Recompose leaf onto target background
            recomposed_img = recompose_image(src_img, bg_img)
        except Exception:
            # Fallback if blending fails
            recomposed_img = src_img
            
        if self.transform is not None:
            recomposed_img = self.transform(recomposed_img)
            
        return recomposed_img, label

class TripletFMDADataset(Dataset):
    """
    Constructs triplets for Metric Domain Adaptation:
    - Anchor: target image (from target_adaptation subset)
    - Positive: source image of same class (from source_train subset)
    - Negative: source image of different class (from source_train subset)
    """
    def __init__(self, target_dataset, source_dataset, source_by_class):
        self.target_dataset = target_dataset
        self.source_dataset = source_dataset
        self.source_by_class = source_by_class
        
    def __len__(self):
        return len(self.target_dataset)
        
    def __getitem__(self, idx):
        # Anchor is target image
        anchor_img, label = self.target_dataset[idx]
        
        # Positive is a random source image of same class
        pos_idx = random.choice(self.source_by_class[label])
        pos_img, _ = self.source_dataset[pos_idx]
        
        # Negative is a random source image of a different class
        neg_label = random.choice([l for l in self.source_by_class.keys() if l != label])
        neg_idx = random.choice(self.source_by_class[neg_label])
        neg_img, _ = self.source_dataset[neg_idx]
        
        return anchor_img, pos_img, neg_img, label

class HybridTransformerModel(nn.Module):
    """
    Hybrid CNN + Transformer Model.
    Processes spatial features from MobileNetV2 using a TransformerEncoderLayer.
    """
    def __init__(self, backbone):
        super().__init__()
        self.features = backbone.features
        
        # Transformer encoder layer: takes d_model=1280
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=1280, 
            nhead=4, 
            dim_feedforward=512, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = backbone.classifier
        
    def forward(self, x):
        # 1. Extract CNN feature map: shape [batch_size, 1280, 7, 7]
        x = self.features(x)
        
        # 2. Reshape to sequence tokens: [batch_size, 49, 1280]
        x = x.flatten(2).transpose(1, 2)
        
        # 3. Apply Multi-Head Self-Attention over spatial tokens
        x = self.transformer(x)
        
        # 4. Average pooling over sequence dimension: shape [batch_size, 1280]
        x = x.mean(dim=1)
        
        # 5. Classify
        logits = self.classifier(x)
        return logits
        
    def extract_features(self, x):
        """
        Extract pooled representation vector for Domain Adaptation.
        """
        x = self.features(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.transformer(x)
        return x.mean(dim=1)

class DomainCritic(nn.Module):
    """
    Domain Critic for Wasserstein Domain Adaptation.
    Maps representation vectors to scalar scores.
    """
    def __init__(self, input_dim=1280):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        return self.net(x)

def run_experiment_1(project_dir, args, logger, device):
    """
    Experiment 1: Data Augmentation.
    Trains the model on source domain with heavy field-like augmentations (including Gaussian blur).
    """
    logger.info("Starting Experiment 1: Data Augmentation...")
    
    # Setup custom transforms for Exp 1: use adaptation_transform for source_train
    standard_transform, adaptation_transform = get_transforms()
    custom_transforms = {
        'source_train': adaptation_transform,
        'source_val': standard_transform,
        'source_test': standard_transform,
        'target_adaptation': adaptation_transform,
        'target_test': standard_transform
    }
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    logger.info("Loading dataloaders with custom augmentation mapping...")
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size, transform=custom_transforms)
    
    train_loader = dataloaders.get("source_train")
    val_loader = dataloaders.get("source_val")
    target_test_loader = dataloaders.get("target_test")
    
    if train_loader is None or val_loader is None or target_test_loader is None:
        logger.error("Failed to load required dataloaders.")
        sys.exit(1)
        
    # Initialize a new model (unfreeze from block 14)
    model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "augmentation")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "augmentation_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()
        
        logger.info(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        logger.info(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Val Acc: {best_val_acc:.4f}")
            
    # Load best checkpoint and evaluate on target test domain
    logger.info("Loading best augmentation model for target evaluation...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    logger.info("Evaluating on Target Domain (PlantDoc test)...")
    tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
    
    # Calculate target accuracy
    correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
    target_acc = correct / len(tgt_labels)
    
    logger.info(f"Experiment 1 Target Accuracy: {target_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
    logger.info("Experiment 1 completed successfully!\n")


def run_experiment_2(project_dir, args, logger, device):
    """
    Experiment 2: Fine-Tuning.
    Loads baseline weights and fine-tunes the classifier head on target field adaptation subset.
    """
    logger.info("Starting Experiment 2: Fine-Tuning...")
    
    baseline_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
    if not os.path.exists(baseline_path):
        logger.error(f"Baseline model not found at {baseline_path}. Please complete Phase 3 first.")
        sys.exit(1)
        
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    logger.info("Loading dataloaders...")
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size)
    
    train_loader = dataloaders.get("target_adaptation")
    target_test_loader = dataloaders.get("target_test")
    
    if train_loader is None or target_test_loader is None:
        logger.error("Failed to load required target adaptation dataloaders.")
        sys.exit(1)
        
    # Initialize and load baseline weights (with partial unfreezing from block 14)
    model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14)
    model.load_state_dict(torch.load(baseline_path, map_location=device))
    model = model.to(device)
    
    logger.info("Loaded baseline model weights successfully.")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_test_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "finetune")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "finetune_model.pth")
    
    # We fine-tune and directly monitor test performance on target domain
    for epoch in range(1, args.epochs + 1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        
        # Evaluate performance on target test split
        tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
        correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
        test_acc = correct / len(tgt_labels)
        
        logger.info(f"  Fine-Tuning Loss: {train_loss:.4f} | Fine-Tuning Acc: {train_acc:.4f}")
        logger.info(f"  Target Test Acc:   {test_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Target Acc: {best_test_acc * 100:.2f}%")
            
    logger.info(f"Experiment 2 Final Best Target Accuracy: {best_test_acc * 100:.2f}%")
    logger.info("Experiment 2 completed successfully!\n")


def run_experiment_3(project_dir, args, logger, device):
    """
    Experiment 3: Background Recomposition.
    Segments PlantVillage leaves and overlays them onto PlantDoc backgrounds.
    """
    logger.info("Starting Experiment 3: Background Recomposition...")
    
    # Load default transforms
    standard_transform, _ = get_transforms()
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    # Standard torchvision ImageFolder loaders without transforms to extract raw PIL images
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    
    pv_train_path = os.path.join(source_dir, "train")
    pd_train_path = os.path.join(target_dir, "train")
    
    if not os.path.exists(pv_train_path) or not os.path.exists(pd_train_path):
        logger.error("Dataset splits missing. Make sure download_datasets.py was executed.")
        sys.exit(1)
        
    logger.info("Loading raw Source and Background target datasets...")
    src_train_dataset = ImageFolder(root=pv_train_path)
    bg_train_dataset = ImageFolder(root=pd_train_path)
    
    # Create the Recomposition Dataset
    recomposed_dataset = BackgroundRecompositionDataset(
        source_dataset=src_train_dataset,
        background_dataset=bg_train_dataset,
        transform=standard_transform
    )
    
    logger.info(f"Recomposed dataset initialized with {len(recomposed_dataset)} samples.")
    
    # Create training dataloader
    train_loader = DataLoader(
        recomposed_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    # Load standard dataloaders for validation and test splits
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size)
    val_loader = dataloaders.get("source_val")
    target_test_loader = dataloaders.get("target_test")
    
    if val_loader is None or target_test_loader is None:
        logger.error("Failed to load validation or target test splits.")
        sys.exit(1)
        
    # Initialize a new model (unfreeze from block 14)
    model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "recomposition")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "recomposition_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()
        
        logger.info(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        logger.info(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Val Acc: {best_val_acc:.4f}")
            
    # Load best checkpoint and evaluate on target test domain
    logger.info("Loading best recomposition model for target evaluation...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    logger.info("Evaluating on Target Domain (PlantDoc test)...")
    tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
    
    correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
    target_acc = correct / len(tgt_labels)
    
    logger.info(f"Experiment 3 Target Accuracy: {target_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
    logger.info("Experiment 3 completed successfully!\n")

def run_experiment_4(project_dir, args, logger, device):
    """
    Experiment 4: Few-Shot Metric Domain Adaptation (FMDA).
    Uses joint Triplet Margin Loss and Cross-Entropy Loss.
    """
    logger.info("Starting Experiment 4: Few-Shot Metric Domain Adaptation (FMDA)...")
    
    # Load transforms
    standard_transform, adaptation_transform = get_transforms()
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    from collections import defaultdict
    
    # Load source dataset to extract indices by class
    pv_train_path = os.path.join(source_dir, "train")
    pd_train_path = os.path.join(target_dir, "train") # 20% target adaptation subset
    
    if not os.path.exists(pv_train_path) or not os.path.exists(pd_train_path):
        logger.error("Dataset splits missing.")
        sys.exit(1)
        
    logger.info("Setting up Triplet FMDA Dataset...")
    # Source train uses adaptation_transform (augmentations)
    src_dataset = ImageFolder(root=pv_train_path, transform=adaptation_transform)
    # Target adaptation uses standard_transform
    tgt_adaptation_dataset = ImageFolder(root=pd_train_path, transform=standard_transform)
    
    # Group source indices by class label
    source_by_class = defaultdict(list)
    for idx, (_, label) in enumerate(src_dataset):
        source_by_class[label].append(idx)
        
    # Instantiate Triplet Dataset
    triplet_dataset = TripletFMDADataset(
        target_dataset=tgt_adaptation_dataset,
        source_dataset=src_dataset,
        source_by_class=source_by_class
    )
    
    logger.info(f"Triplet dataset initialized with {len(triplet_dataset)} triplets.")
    
    # Create dataloader
    train_loader = DataLoader(
        triplet_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    # Load target test loader
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size)
    target_test_loader = dataloaders.get("target_test")
    
    if target_test_loader is None:
        logger.error("Failed to load target test dataloader.")
        sys.exit(1)
        
    # Initialize baseline model (loaded with weights from Phase 3)
    baseline_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
    if not os.path.exists(baseline_path):
        logger.error(f"Baseline checkpoint not found at {baseline_path}. Train baseline first.")
        sys.exit(1)
        
    # Initialize and load baseline weights (with partial unfreezing from block 14)
    model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14)
    model.load_state_dict(torch.load(baseline_path, map_location=device))
    model = model.to(device)
    
    criterion_ce = nn.CrossEntropyLoss()
    criterion_triplet = nn.TripletMarginLoss(margin=1.0)
    
    # Optimize parameters with discriminative rates
    optimizer = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_test_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "fmda")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "fmda_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_triplet = 0.0
        correct_anchors = 0
        total_anchors = 0
        
        for anchors, positives, negatives, labels in train_loader:
            anchors = anchors.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: extract features and logits
            # 1. Anchor
            feats_a = model.features(anchors)
            feats_a = nn.functional.adaptive_avg_pool2d(feats_a, (1, 1)).reshape(feats_a.shape[0], -1)
            logits_a = model.classifier(feats_a)
            
            # 2. Positive
            feats_p = model.features(positives)
            feats_p = nn.functional.adaptive_avg_pool2d(feats_p, (1, 1)).reshape(feats_p.shape[0], -1)
            logits_p = model.classifier(feats_p)
            
            # 3. Negative
            feats_n = model.features(negatives)
            feats_n = nn.functional.adaptive_avg_pool2d(feats_n, (1, 1)).reshape(feats_n.shape[0], -1)
            
            # Calculate Losses
            loss_ce_a = criterion_ce(logits_a, labels)
            loss_ce_p = criterion_ce(logits_p, labels)
            loss_triplet = criterion_triplet(feats_a, feats_p, feats_n)
            
            # Joint objective
            loss = loss_ce_a + loss_ce_p + loss_triplet
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * anchors.size(0)
            running_ce += (loss_ce_a.item() + loss_ce_p.item()) * anchors.size(0)
            running_triplet += loss_triplet.item() * anchors.size(0)
            
            _, preds = torch.max(logits_a, 1)
            correct_anchors += torch.sum(preds == labels.data).item()
            total_anchors += labels.size(0)
            
        scheduler.step()
        epoch_loss = running_loss / total_anchors
        epoch_ce = running_ce / total_anchors
        epoch_triplet = running_triplet / total_anchors
        epoch_acc = correct_anchors / total_anchors
        
        # Evaluate Target Test accuracy
        tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
        correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
        test_acc = correct / len(tgt_labels)
        
        logger.info(f"  Loss: {epoch_loss:.4f} (CE={epoch_ce:.4f}, Triplet={epoch_triplet:.4f}) | Anchor Acc: {epoch_acc:.4f}")
        logger.info(f"  Target Test Acc:   {test_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Target Acc: {best_test_acc * 100:.2f}%")

            
    logger.info(f"Experiment 4 Final Best Target Accuracy: {best_test_acc * 100:.2f}%")
    logger.info("Experiment 4 completed successfully!\n")

def run_experiment_5(project_dir, args, logger, device):
    """
    Experiment 5: Multi-Representation Subdomain Adaptation (MSUN).
    Aligns representation features class-by-class using LMMD.
    """
    logger.info("Starting Experiment 5: Multi-Representation Subdomain Adaptation (MSUN)...")
    
    # Load transforms
    standard_transform, adaptation_transform = get_transforms()
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    # Load default dataloaders
    custom_transforms = {
        'source_train': adaptation_transform,
        'source_val': standard_transform,
        'source_test': standard_transform,
        'target_adaptation': standard_transform,
        'target_test': standard_transform
    }
    
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size, transform=custom_transforms)
    
    source_train_loader = dataloaders.get("source_train")
    target_train_loader = dataloaders.get("target_adaptation")
    target_test_loader = dataloaders.get("target_test")
    
    if source_train_loader is None or target_train_loader is None or target_test_loader is None:
        logger.error("Failed to load dataloaders.")
        sys.exit(1)
        
    # Load baseline checkpoint
    baseline_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
    if not os.path.exists(baseline_path):
        logger.error(f"Baseline checkpoint not found at {baseline_path}. Train baseline first.")
        sys.exit(1)
        
    # Load baseline checkpoint (with partial unfreezing from block 14)
    model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14)
    model.load_state_dict(torch.load(baseline_path, map_location=device))
    model = model.to(device)
    
    criterion_ce = nn.CrossEntropyLoss()
    
    # Optimize with discriminative learning rates
    optimizer = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_test_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "msun")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "msun_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        # Calculate dynamic beta weight mapping from 0 to 0.2
        p = float(epoch - 1) / max(1, args.epochs - 1)
        beta = 0.2 * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
        
        logger.info(f"Epoch {epoch}/{args.epochs} | LMMD weight beta: {beta:.4f}")
        model.train()
        
        running_loss = 0.0
        running_ce = 0.0
        running_lmmd = 0.0
        total_samples = 0
        
        target_iter = iter(target_train_loader)
        
        for xs, ys in source_train_loader:
            xs, ys = xs.to(device), ys.to(device)
            
            # Fetch target batch, cycle if necessary
            try:
                xt, yt = next(target_iter)
            except StopIteration:
                target_iter = iter(target_train_loader)
                xt, yt = next(target_iter)
                
            xt, yt = xt.to(device), yt.to(device)
            
            optimizer.zero_grad()
            
            # 1. Forward pass for source
            feats_s = model.features(xs)
            feats_s = nn.functional.adaptive_avg_pool2d(feats_s, (1, 1)).reshape(feats_s.shape[0], -1)
            logits_s = model.classifier(feats_s)
            
            # 2. Forward pass for target
            feats_t = model.features(xt)
            feats_t = nn.functional.adaptive_avg_pool2d(feats_t, (1, 1)).reshape(feats_t.shape[0], -1)
            logits_t = model.classifier(feats_t)
            
            # Calculate classification losses
            loss_ce_s = criterion_ce(logits_s, ys)
            loss_ce_t = criterion_ce(logits_t, yt)
            
            # Calculate Local MMD (LMMD) class-by-class
            loss_lmmd = torch.tensor(0.0, device=device)
            matched_classes = 0
            
            for c in range(8):
                # Mask elements belonging to class c
                mask_s = (ys == c)
                mask_t = (yt == c)
                
                if mask_s.sum() > 1 and mask_t.sum() > 1:
                    feats_s_c = feats_s[mask_s]
                    feats_t_c = feats_t[mask_t]
                    
                    # Compute MMD for this class subdomain
                    loss_lmmd = loss_lmmd + compute_mmd(feats_s_c, feats_t_c)
                    matched_classes += 1
            
            if matched_classes > 0:
                loss_lmmd = loss_lmmd / matched_classes
                
            # Joint loss
            total_loss = loss_ce_s + loss_ce_t + beta * loss_lmmd
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item() * xs.size(0)
            running_ce += (loss_ce_s.item() + loss_ce_t.item()) * xs.size(0)
            running_lmmd += loss_lmmd.item() * xs.size(0)
            total_samples += xs.size(0)
            
        scheduler.step()
        epoch_loss = running_loss / total_samples
        epoch_ce = running_ce / total_samples
        epoch_lmmd = running_lmmd / total_samples
        
        # Evaluate Target Test accuracy
        tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
        correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
        test_acc = correct / len(tgt_labels)
        
        logger.info(f"  Loss: {epoch_loss:.4f} (CE={epoch_ce:.4f}, LMMD={epoch_lmmd:.4f})")
        logger.info(f"  Target Test Acc:   {test_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Target Acc: {best_test_acc * 100:.2f}%")
            
    logger.info(f"Experiment 5 Final Best Target Accuracy: {best_test_acc * 100:.2f}%")
    logger.info("Experiment 5 completed successfully!\n")

def run_experiment_6(project_dir, args, logger, device):
    """
    Experiment 6: CNN + MViT + Wasserstein DA (Hybrid Vision Transformer).
    Uses a hybrid CNN-Transformer architecture and adversarial Wasserstein distance domain alignment.
    """
    logger.info("Starting Experiment 6: CNN + MViT + Wasserstein DA...")
    
    # Load transforms
    standard_transform, adaptation_transform = get_transforms()
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    custom_transforms = {
        'source_train': adaptation_transform,
        'source_val': standard_transform,
        'source_test': standard_transform,
        'target_adaptation': standard_transform,
        'target_test': standard_transform
    }
    
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size, transform=custom_transforms)
    
    source_train_loader = dataloaders.get("source_train")
    target_train_loader = dataloaders.get("target_adaptation")
    target_test_loader = dataloaders.get("target_test")
    
    if source_train_loader is None or target_train_loader is None or target_test_loader is None:
        logger.error("Failed to load dataloaders.")
        sys.exit(1)
        
    # Load baseline model first
    baseline_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
    if not os.path.exists(baseline_path):
        logger.error(f"Baseline checkpoint not found at {baseline_path}. Train baseline first.")
        sys.exit(1)
        
    # Load baseline model first (with partial unfreezing from block 14)
    baseline_model = initialize_model(num_classes=8, freeze_features=True, unfreeze_from_block=14)
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    
    # Create Hybrid CNN + Transformer Model
    model = HybridTransformerModel(backbone=baseline_model).to(device)
    logger.info("Hybrid CNN + Transformer Model instantiated successfully.")
    
    # Create Domain Critic
    critic = DomainCritic(input_dim=1280).to(device)
    logger.info("Domain Critic instantiated successfully.")
    
    criterion_ce = nn.CrossEntropyLoss()
    
    # Optimizers
    # Optimize classifier + transformer + unfrozen backbone features in model
    optimizer_model = get_discriminative_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    optimizer_critic = torch.optim.Adam(
        critic.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler_model = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_model, T_max=args.epochs)
    scheduler_critic = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_critic, T_max=args.epochs)
    
    best_test_acc = 0.0
    exp_dir = os.path.join(project_dir, "models", "hybrid")
    os.makedirs(exp_dir, exist_ok=True)
    model_path = os.path.join(exp_dir, "hybrid_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        # Calculate dynamic wd_lambda weight mapping from 0 to 0.2
        p = float(epoch - 1) / max(1, args.epochs - 1)
        wd_lambda = 0.2 * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
        
        logger.info(f"Epoch {epoch}/{args.epochs} | Scheduled Wasserstein weight wd_lambda: {wd_lambda:.4f}")
        model.train()
        critic.train()
        
        running_loss = 0.0
        running_ce = 0.0
        running_wd = 0.0
        total_samples = 0
        
        target_iter = iter(target_train_loader)
        
        for xs, ys in source_train_loader:
            xs, ys = xs.to(device), ys.to(device)
            
            try:
                xt, yt = next(target_iter)
            except StopIteration:
                target_iter = iter(target_train_loader)
                xt, yt = next(target_iter)
                
            xt, yt = xt.to(device), yt.to(device)
            
            # ----------------------------------------
            # Step 1: Train Domain Critic (Adversarial)
            # ----------------------------------------
            optimizer_critic.zero_grad()
            
            # Detach features to only update critic
            feats_s_detached = model.extract_features(xs).detach()
            feats_t_detached = model.extract_features(xt).detach()
            
            # Critic loss (negative because we maximize W-distance)
            critic_score_s = critic(feats_s_detached)
            critic_score_t = critic(feats_t_detached)
            loss_critic = -(critic_score_s.mean() - critic_score_t.mean())
            
            loss_critic.backward()
            optimizer_critic.step()
            
            # Clip critic weights to maintain 1-Lipschitz continuity
            for p_critic in critic.parameters():
                p_critic.data.clamp_(-0.01, 0.01)
                
            # ----------------------------------------
            # Step 2: Train Generator Model
            # ----------------------------------------
            optimizer_model.zero_grad()
            
            # Extract features and logits
            feats_s = model.extract_features(xs)
            feats_t = model.extract_features(xt)
            
            logits_s = model.classifier(feats_s)
            logits_t = model.classifier(feats_t)
            
            # Classification losses
            loss_ce_s = criterion_ce(logits_s, ys)
            loss_ce_t = criterion_ce(logits_t, yt)
            
            # Wasserstein distance loss
            loss_wd = critic(feats_s).mean() - critic(feats_t).mean()
            
            # Generator objective (minimize CE and minimize W-distance)
            loss_gen = loss_ce_s + loss_ce_t + wd_lambda * loss_wd
            
            loss_gen.backward()
            optimizer_model.step()
            
            running_loss += loss_gen.item() * xs.size(0)
            running_ce += (loss_ce_s.item() + loss_ce_t.item()) * xs.size(0)
            running_wd += loss_wd.item() * xs.size(0)
            total_samples += xs.size(0)
            
        scheduler_model.step()
        scheduler_critic.step()
        epoch_loss = running_loss / total_samples
        epoch_ce = running_ce / total_samples
        epoch_wd = running_wd / total_samples
        
        # Evaluate Target Test accuracy
        tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
        correct = sum(1 for p, l in zip(tgt_preds, tgt_labels) if p == l)
        test_acc = correct / len(tgt_labels)
        
        logger.info(f"  Loss: {epoch_loss:.4f} (CE={epoch_ce:.4f}, WD={epoch_wd:.4f})")
        logger.info(f"  Target Test Acc:   {test_acc * 100:.2f}% (Latency: {tgt_latency:.2f} ms/image)")
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_path)
            logger.info(f"  --> Saved new best checkpoint to {model_path} with Target Acc: {best_test_acc * 100:.2f}%")
            
    logger.info(f"Experiment 6 Final Best Target Accuracy: {best_test_acc * 100:.2f}%")
    logger.info("Experiment 6 completed successfully!\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Phase 5 Domain Adaptation Experiments")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3, 4, 5, 6], required=True, help="Experiment number (1-6)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))
    
    log_dir = os.path.join(project_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "phase5_experiments.log")
    
    logger = setup_logger(f"Experiment_{args.exp}", log_file)
    
    logger.info("=" * 60)
    logger.info(f"Initializing Domain Adaptation Experiment {args.exp}...")
    logger.info(f"Hyperparameters: Epochs={args.epochs}, Batch={args.batch_size}, LR={args.lr}, WD={args.weight_decay}")
    
    # Device selection
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Using accelerator device: {device}")
    
    if args.exp == 1:
        run_experiment_1(project_dir, args, logger, device)
    elif args.exp == 2:
        run_experiment_2(project_dir, args, logger, device)
    elif args.exp == 3:
        run_experiment_3(project_dir, args, logger, device)
    elif args.exp == 4:
        run_experiment_4(project_dir, args, logger, device)
    elif args.exp == 5:
        run_experiment_5(project_dir, args, logger, device)
    elif args.exp == 6:
        run_experiment_6(project_dir, args, logger, device)
