"""
evaluate.py - Code for cross-domain testing, latency profiling, metrics reporting, and confusion matrices.
"""

import time
import torch
from sklearn.metrics import classification_report, confusion_matrix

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
