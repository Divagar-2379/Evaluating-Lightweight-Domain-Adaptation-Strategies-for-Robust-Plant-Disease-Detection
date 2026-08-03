"""
verification.py - Run unit tests, Grad-CAM explainability, and performance profiling.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.append(script_dir)

from data_loader import get_dataloaders
from preprocessing import get_transforms
from train import initialize_model
from evaluate import evaluate_model
from gradcam import GradCAM
from utils import setup_logger
from experiments import HybridTransformerModel

def test_dataloader_integrity(logger, source_dir, target_dir):
    """
    Unit test: check batch shapes, channels, ranges, and target class label indexing.
    """
    logger.info("--- RUNNING DATALOADER INTEGRITY UNIT TESTS ---")
    try:
        dataloaders = get_dataloaders(source_dir, target_dir, batch_size=32)
        for name, loader in dataloaders.items():
            if loader is None:
                continue
            images, labels = next(iter(loader))
            logger.info(f"Loader '{name}': Batch Image Shape={list(images.shape)}, Labels Shape={list(labels.shape)}")
            
            # Unit Assertions
            assert images.ndim == 4, f"Expected 4D image tensor, got shape {images.shape}"
            assert images.size(1) == 3, f"Expected 3 color channels, got shape {images.shape}"
            assert images.size(2) == 224 and images.size(3) == 224, f"Expected 224x224, got shape {images.shape}"
            assert torch.all(labels >= 0) and torch.all(labels < 8), f"Labels must be within [0, 7]"
            
            # Check scaling
            mean_val = images.mean().item()
            assert -3.0 <= mean_val <= 3.0, f"Expected standardized image features, got mean {mean_val}"
            
        logger.info("[SUCCESS] Dataloader unit tests passed successfully!\n")
    except Exception as e:
        logger.error(f"[FAILURE] Dataloader unit tests failed: {str(e)}")
        sys.exit(1)

def save_gradcam_overlay(image_tensor, heatmap, output_path):
    """
    Superimposes the Grad-CAM heatmap onto the original normalized image tensor.
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * std + mean) * 255.0
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    
    heatmap_255 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_255, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
    Image.fromarray(overlay).save(output_path)

def run_explainability_test(logger, model_path, target_test_loader, device):
    """
    Explainability test: generate Grad-CAM overlays to verify lesion activation vs background.
    """
    logger.info("--- RUNNING GRAD-CAM EXPLAINABILITY VISUAL CHECK ---")
    if not os.path.exists(model_path):
        logger.warning(f"Skipping Grad-CAM: MSUN model checkpoint not found at {model_path}.")
        return
        
    model = initialize_model(num_classes=8, freeze_features=True)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    # Target last conv layer in MobileNetV2
    target_layer = model.features[-1]
    
    # Setup Grad-CAM instance
    cam = GradCAM(model, target_layer)
    
    output_dir = os.path.join(project_dir, "results", "gradcam")
    os.makedirs(output_dir, exist_ok=True)
    
    # Get a batch of samples
    images, labels = next(iter(target_test_loader))
    
    saved_count = 0
    for idx in range(min(5, len(images))):
        img_tensor = images[idx].unsqueeze(0).to(device)
        label = labels[idx].item()
        
        heatmap = cam.generate_heatmap(img_tensor, class_idx=label)
        
        output_file = os.path.join(output_dir, f"target_sample_{idx}.png")
        save_gradcam_overlay(images[idx], heatmap, output_file)
        logger.info(f"Saved Grad-CAM explainability map for sample {idx} (class={label}) to {output_file}")
        saved_count += 1
        
    logger.info(f"[SUCCESS] Saved {saved_count} Grad-CAM visualizations to results/gradcam/.\n")

def profile_resource_efficiency(logger, source_dir, target_dir, device):
    """
    Profiles model file size, parameter counts, and inference latency.
    """
    logger.info("--- RUNNING SYSTEM RESOURCE PROFILING ---")
    
    model_configs = {
        "Baseline": {"path": "models/baseline/baseline_model.pth", "type": "mobilenet"},
        "Exp 1: Augmentation": {"path": "models/augmentation/augmentation_model.pth", "type": "mobilenet"},
        "Exp 2: Fine-Tuning": {"path": "models/finetune/finetune_model.pth", "type": "mobilenet"},
        "Exp 3: Recomposition": {"path": "models/recomposition/recomposition_model.pth", "type": "mobilenet"},
        "Exp 4: Few-Shot Metric DA": {"path": "models/fmda/fmda_model.pth", "type": "mobilenet"},
        "Exp 5: MSUN": {"path": "models/msun/msun_model.pth", "type": "mobilenet"},
        "Exp 6: CNN + MViT + WDA (Hybrid)": {"path": "models/hybrid/hybrid_model.pth", "type": "hybrid"}
    }
    
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=32)
    test_loader = dataloaders.get("target_test")
    if test_loader is None:
        logger.error("Target test dataloader is missing. Cannot profile latency.")
        return
        
    logger.info("| Strategy | Parameters (M) | File Size (MB) | Avg Latency (ms/img) | Status |")
    logger.info("|---|---|---|---|---|")
    
    for name, config in model_configs.items():
        rel_path = config["path"]
        abs_path = os.path.join(project_dir, rel_path)
        
        if not os.path.exists(abs_path):
            logger.info(f"| {name} | - | - | - | Not Found |")
            continue
            
        # 1. File Size
        file_size_mb = os.path.getsize(abs_path) / (1024 * 1024)
        
        # 2. Instantiate and load
        if config["type"] == "hybrid":
            base = initialize_model(num_classes=8, freeze_features=True)
            model = HybridTransformerModel(backbone=base)
        else:
            model = initialize_model(num_classes=8, freeze_features=True)
            
        model.load_state_dict(torch.load(abs_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        # 3. Parameters count
        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        
        # 4. Latency
        latencies = []
        with torch.no_grad():
            # Warm up
            warm_images, _ = next(iter(test_loader))
            warm_images = warm_images.to(device)
            for _ in range(5):
                _ = model(warm_images[:1])
                
            # Measure
            sample_count = 0
            for images, _ in test_loader:
                images = images.to(device)
                for i in range(len(images)):
                    single_tensor = images[i].unsqueeze(0)
                    
                    if device.type == "mps":
                        torch.mps.synchronize()
                    elif device.type == "cuda":
                        torch.cuda.synchronize()
                        
                    start_time = time.perf_counter()
                    _ = model(single_tensor)
                    
                    if device.type == "mps":
                        torch.mps.synchronize()
                    elif device.type == "cuda":
                        torch.cuda.synchronize()
                        
                    latency_ms = (time.perf_counter() - start_time) * 1000.0
                    latencies.append(latency_ms)
                    
                sample_count += len(images)
                if sample_count >= 100:  # Profile over ~100 images for speed and consistency
                    break
                    
        avg_latency = sum(latencies) / len(latencies)
        logger.info(f"| {name} | {param_count:.3f}M | {file_size_mb:.2f} MB | {avg_latency:.2f} ms | Loaded |")

if __name__ == "__main__":
    log_dir = os.path.join(project_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "phase6_testing.log")
    
    logger = setup_logger("Phase6_Testing", log_file)
    logger.info("============================================================")
    logger.info("Initializing Phase 6 System Verification & Testing Suite...")
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    logger.info(f"Using device: {device}")
    
    # 1. Run loader unit tests
    test_dataloader_integrity(logger, source_dir, target_dir)
    
    # 2. Run Grad-CAM Explainability using the best performing adapted model (MSUN)
    msun_model_path = os.path.join(project_dir, "models", "msun", "msun_model.pth")
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=32)
    target_test_loader = dataloaders.get("target_test")
    
    if target_test_loader is not None:
        run_explainability_test(logger, msun_model_path, target_test_loader, device)
        
    # 3. Profile footprint & latency across all models
    profile_resource_efficiency(logger, source_dir, target_dir, device)
    
    logger.info("Phase 6 System Verification completed successfully!")
