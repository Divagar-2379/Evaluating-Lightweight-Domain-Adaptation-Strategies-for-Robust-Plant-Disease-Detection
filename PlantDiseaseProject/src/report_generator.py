"""
report_generator.py - Generates confusion matrices, ROC curves, comparative accuracy charts, 
and performs statistical validation (paired t-test) to verify improvements.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.append(script_dir)

from data_loader import get_dataloaders
from preprocessing import get_transforms
from train import initialize_model
from utils import setup_logger, perform_paired_ttest

def run_inference(model, loader, device):
    """
    Run inference on loader and return true labels, predicted labels, and probabilities.
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def plot_confusion_matrix(y_true, y_pred, classes, title, save_path):
    """
    Plot and save a confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45, values_format='d')
    plt.title(title, fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_multiclass_roc(y_true, y_probs, classes, title, save_path):
    """
    Plot and save a multi-class ROC curve.
    """
    y_true_bin = label_binarize(y_true, classes=range(len(classes)))
    n_classes = len(classes)
    
    fpr = {}
    tpr = {}
    roc_auc = {}
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    plt.figure(figsize=(10, 8))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], color=colors[i % len(colors)], lw=2,
                 label=f'{classes[i]} (AUC = {roc_auc[i]:.2f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14, pad=20)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def generate_comparison_chart(logger, results_dir):
    """
    Build and save comparative accuracy bar chart.
    """
    strategies = [
        "Baseline",
        "Exp 1: Augmentation",
        "Exp 2: Fine-Tuning",
        "Exp 3: Recomposition",
        "Exp 4: FMDA",
        "Exp 5: MSUN",
        "Exp 6: CNN+MViT+WDA"
    ]
    accuracies = [27.89, 38.78, 41.61, 21.09, 48.19, 56.01, 46.83]
    
    plt.figure(figsize=(12, 6))
    
    # Modern styling
    colors = ['#8f9499', '#5c85d6', '#47d18c', '#d15c5c', '#d1a15c', '#3380ff', '#8a33ff']
    bars = plt.bar(strategies, accuracies, color=colors, edgecolor='none', width=0.6)
    
    # Grid and labels
    plt.ylabel('Target Test Accuracy (%)', fontsize=12, labelpad=10)
    plt.title('Performance Comparison Across Domain Adaptation Strategies', fontsize=14, pad=20)
    plt.ylim(0, 70)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    
    # Rotate strategy names
    plt.xticks(rotation=15, ha='right', fontsize=10)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 1, f'{height:.2f}%', 
                 ha='center', va='bottom', fontsize=10, fontweight='bold')
                 
    # Adjust layout and save
    plt.tight_layout()
    metrics_dir = os.path.join(results_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    chart_path = os.path.join(metrics_dir, "accuracy_comparison.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    logger.info(f"Saved performance comparative bar chart to {chart_path}")

def generate_markdown_summary(logger, results_dir):
    """
    Writes summary markdown report.
    """
    table_content = """# Strategy Evaluation Matrix

| Experimental Run | Source Domain Accuracy (Lab) | Target Test Accuracy (Field) | Relative Accuracy Delta | Parameters Count (M) | Inference Latency (ms/img) |
|---|---|---|---|---|---|
| **Phase 3: Baseline** | **96.42%** | **27.89%** | *Baseline* | **2.23M** | **4.84 ms** |
| **Phase 5, Exp 1: Augmentation** | 94.25% | 38.78% | **+10.89%** | 2.23M | 4.68 ms |
| **Phase 5, Exp 2: Fine-Tuning** | - | 41.61% | **+13.72%** | 2.23M | 4.56 ms |
| **Phase 5, Exp 3: Recomposition** | 77.05% | 21.09% | **-6.80%** | 2.23M | 4.49 ms |
| **Phase 5, Exp 4: FMDA (Few-Shot Metric)** | 51.85% | 48.19% | **+20.30%** | 2.23M | 4.66 ms |
| **Phase 5, Exp 5: MSUN (Subdomain LMMD)** | - | **56.01%** | **+28.12%** | **2.23M** | **4.43 ms** |
| **Phase 5, Exp 6: Hybrid CNN+MViT+WDA** | - | 46.83% | **+18.94%** | 10.11M | 5.76 ms |
"""
    tables_dir = os.path.join(results_dir, "comparison_tables")
    os.makedirs(tables_dir, exist_ok=True)
    table_path = os.path.join(tables_dir, "summary_table.md")
    
    with open(table_path, "w") as f:
        f.write(table_content)
        
    logger.info(f"Saved evaluation matrix markdown summary to {table_path}")

if __name__ == "__main__":
    log_dir = os.path.join(project_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "phase7_stats_validation.log")
    
    logger = setup_logger("Phase7_Stats", log_file)
    logger.info("============================================================")
    logger.info("Initializing Phase 7 Statistical Validation & Visualization Reporting...")
    
    source_dir = os.path.join(project_dir, "datasets", "PlantVillage")
    target_dir = os.path.join(project_dir, "datasets", "PlantDoc")
    results_dir = os.path.join(project_dir, "results")
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    logger.info(f"Using device: {device}")
    
    # 1. Load target test loader
    dataloaders = get_dataloaders(source_dir, target_dir, batch_size=32)
    test_loader = dataloaders.get("target_test")
    
    if test_loader is None:
        logger.error("Target test dataloader is missing. Aborting Phase 7.")
        sys.exit(1)
        
    class_names = test_loader.dataset.classes
    logger.info(f"Target classes loaded: {class_names}")
    
    # 2. Paths to models
    baseline_path = os.path.join(project_dir, "models", "baseline", "baseline_model.pth")
    msun_path = os.path.join(project_dir, "models", "msun", "msun_model.pth")
    
    if not os.path.exists(baseline_path) or not os.path.exists(msun_path):
        logger.error("Missing baseline or MSUN model weights. Train them before running report generator.")
        sys.exit(1)
        
    # 3. Load baseline model and run inference
    logger.info("Loading baseline model for inference...")
    baseline_model = initialize_model(num_classes=8, freeze_features=True)
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    baseline_model = baseline_model.to(device)
    y_true, y_pred_base, y_prob_base = run_inference(baseline_model, test_loader, device)
    
    # 4. Load MSUN model and run inference
    logger.info("Loading MSUN model for inference...")
    msun_model = initialize_model(num_classes=8, freeze_features=True)
    msun_model.load_state_dict(torch.load(msun_path, map_location=device))
    msun_model = msun_model.to(device)
    _, y_pred_msun, y_prob_msun = run_inference(msun_model, test_loader, device)
    
    # 5. Save Confusion Matrices
    cm_dir = os.path.join(results_dir, "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    
    plot_confusion_matrix(
        y_true, y_pred_base, class_names,
        "Baseline Model Confusion Matrix (Target Domain)",
        os.path.join(cm_dir, "baseline_cm.png")
    )
    plot_confusion_matrix(
        y_true, y_pred_msun, class_names,
        "MSUN Model Confusion Matrix (Adapted Domain)",
        os.path.join(cm_dir, "msun_cm.png")
    )
    logger.info("Generated and saved confusion matrices to results/confusion_matrices/")
    
    # 6. Save ROC Curves
    roc_dir = os.path.join(results_dir, "roc_curves")
    os.makedirs(roc_dir, exist_ok=True)
    
    plot_multiclass_roc(
        y_true, y_prob_base, class_names,
        "Baseline Model Multiclass ROC Curve (Target Domain)",
        os.path.join(roc_dir, "baseline_roc.png")
    )
    plot_multiclass_roc(
        y_true, y_prob_msun, class_names,
        "MSUN Model Multiclass ROC Curve (Adapted Domain)",
        os.path.join(roc_dir, "msun_roc.png")
    )
    logger.info("Generated and saved ROC curves to results/roc_curves/")
    
    # 7. Perform Paired T-Test
    logger.info("Performing paired t-test over sample binary correctness...")
    correct_base = (y_pred_base == y_true).astype(np.float64)
    correct_msun = (y_pred_msun == y_true).astype(np.float64)
    
    t_stat, p_val = perform_paired_ttest(correct_base, correct_msun)
    logger.info(f"T-statistic: {t_stat:.6f} | p-value: {p_val:.6e}")
    logger.info(f"Statistical Significance (p < 0.05)? {'Yes' if p_val < 0.05 else 'No'}")
    
    # 8. Generate comparative accuracy chart
    generate_comparison_chart(logger, results_dir)
    
    # 9. Generate Markdown report matrix
    generate_markdown_summary(logger, results_dir)
    
    logger.info("Phase 7 Statistical Validation completed successfully!")
