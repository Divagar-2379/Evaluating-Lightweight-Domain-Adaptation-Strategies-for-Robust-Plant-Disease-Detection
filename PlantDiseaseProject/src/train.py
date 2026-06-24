"""
train.py - MobileNetV2 initialization, training loops, and weight saving routines.
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

def initialize_model(num_classes=8):
    """
    Initializes MobileNetV2 with pretrained weights and replaces the classifier head.
    """
    # Initialize MobileNetV2 from torchvision
    model = mobilenet_v2(pretrained=True)
    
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
    epoch_acc = correct.double() / total
    
    return epoch_loss, epoch_acc
