import sys
import os
import time
import torch
from sklearn.metrics import classification_report, confusion_matrix

# Setup imports robustly
try:
    from src.data_loader import get_dataloaders
    from src.train import initialize_model
    from src.utils import setup_logger
except ImportError:
    try:
        from data_loader import get_dataloaders
        from train import initialize_model
        from utils import setup_logger
    except ImportError:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data_loader import get_dataloaders
        from train import initialize_model
        from utils import setup_logger

def evaluate_model(model, dataloader, device):
    """
    Evaluates the model and returns classifications, true labels, and latency.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    start_time = time.time()
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    total_time = time.time() - start_time
    avg_latency = (total_time / len(dataloader.dataset)) * 1000  # ms/image
    
    return all_labels, all_preds, avg_latency

def print_metrics(labels, preds):
    """
    Prints standard classification metrics: Accuracy, Precision, Recall, F1-Score.
    """
    report = classification_report(labels, preds, output_dict=True)
    print("Classification Report:")
    print(classification_report(labels, preds))
    return report

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate baseline model on Source & Target test sets to measure Domain Shift")
    parser.add_argument("--model_path", type=str, default=None, help="Path to the model weights checkpoint (.pth)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    
    args = parser.parse_args()
    
    # Setup directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))
    
    # Determine model path
    if args.model_path is None:
        args.model_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
        
    log_dir = os.path.join(project_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "phase4_domain_shift.log")
    
    logger = setup_logger("DomainShiftEval", log_file)
    
    logger.info("Initializing baseline model evaluation for domain shift quantification...")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Batch size: {args.batch_size}")
    
    # Initialize model and load weights
    model = initialize_model(num_classes=8, freeze_features=True)
    if not os.path.exists(args.model_path):
        logger.error(f"Checkpoint not found at {args.model_path}. Please train the model first.")
        sys.exit(1)
        
    # Select device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")
    
    # Load state dict
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        logger.info(f"Successfully loaded model checkpoint from {args.model_path}")
    except Exception as e:
        logger.error(f"Error loading checkpoint: {e}")
        sys.exit(1)
        
    model = model.to(device)
    
    # Load dataloaders
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    
    logger.info(f"Loading datasets from PV: {source_dir}, PD: {target_dir}")
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=args.batch_size)
    
    source_test_loader = dataloaders.get("source_test")
    target_test_loader = dataloaders.get("target_test")
    
    if source_test_loader is None or target_test_loader is None:
        logger.error("Failed to load source_test or target_test loaders. Verify dataset directories.")
        sys.exit(1)
        
    # Evaluate on Source Domain (PlantVillage test)
    logger.info("Evaluating on Source Domain (PlantVillage test)...")
    src_labels, src_preds, src_latency = evaluate_model(model, source_test_loader, device)
    src_report = classification_report(src_labels, src_preds, target_names=source_test_loader.dataset.classes, output_dict=True)
    src_acc = src_report["accuracy"]
    
    logger.info("\nSource Domain (PlantVillage) Classification Report:")
    logger.info(classification_report(src_labels, src_preds, target_names=source_test_loader.dataset.classes))
    logger.info(f"Source average latency: {src_latency:.2f} ms/image")
    
    # Evaluate on Target Domain (PlantDoc test)
    logger.info("Evaluating on Target Domain (PlantDoc test)...")
    tgt_labels, tgt_preds, tgt_latency = evaluate_model(model, target_test_loader, device)
    tgt_report = classification_report(tgt_labels, tgt_preds, target_names=target_test_loader.dataset.classes, output_dict=True)
    tgt_acc = tgt_report["accuracy"]
    
    logger.info("\nTarget Domain (PlantDoc) Classification Report:")
    logger.info(classification_report(tgt_labels, tgt_preds, target_names=target_test_loader.dataset.classes))
    logger.info(f"Target average latency: {tgt_latency:.2f} ms/image")
    
    # Quantify Domain Shift
    domain_shift = src_acc - tgt_acc
    logger.info("=" * 60)
    logger.info("DOMAIN SHIFT QUANTIFICATION RESULTS:")
    logger.info(f"  Source Domain (Lab) Accuracy: {src_acc * 100:.2f}%")
    logger.info(f"  Target Domain (Field) Accuracy: {tgt_acc * 100:.2f}%")
    logger.info(f"  Calculated Domain Shift: {domain_shift * 100:.2f}% (Accuracy Drop)")
    logger.info(f"  Source Latency: {src_latency:.2f} ms/image")
    logger.info(f"  Target Latency: {tgt_latency:.2f} ms/image")
    logger.info("=" * 60)
    
    logger.info("Evaluation completed successfully!")
