"""
gradcam.py - Grad-CAM tool to visualize neural network attention maps for explainability testing.
"""

import cv2
import numpy as np
import torch

class GradCAM:
    """
    Computes Grad-CAM visualizations on MobileNetV2 features.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register forward hook
        self.hook = self.target_layer.register_forward_hook(self.save_activation)
        
    def remove_hooks(self):
        """
        Removes the forward hook from the target layer.
        """
        self.hook.remove()
        
    def save_activation(self, module, input, output):
        self.activations = output
        # Capture gradients directly from tensor during backward pass
        def save_grad(grad):
            self.gradients = grad
        output.register_hook(save_grad)
        
    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Generates attention heatmap for a specific input image.
        """
        self.model.eval()
        
        with torch.enable_grad():
            # Enable requires_grad on the input tensor so intermediate activations track gradients
            input_tensor = input_tensor.clone().detach().requires_grad_(True)
            output = self.model(input_tensor)
            
            if class_idx is None:
                class_idx = torch.argmax(output, dim=1).item()
                
            self.model.zero_grad()
            output[0, class_idx].backward()
        
        # Calculate Grad-CAM
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        
        return cam
