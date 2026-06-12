import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.handles = []
        
        # Hook for gradients and activations
        self.handles.append(self.target_layer.register_forward_hook(self.save_activation))
        if hasattr(self.target_layer, 'register_full_backward_hook'):
             self.handles.append(self.target_layer.register_full_backward_hook(self.save_gradient))
        else:
             self.handles.append(self.target_layer.register_backward_hook(self.save_gradient))

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor, target_class=None):
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(output)

        # Zero grads
        self.model.zero_grad()
        
        # Backward pass
        one_hot_output = torch.FloatTensor(1, output.size()[-1]).zero_().to(input_tensor.device)
        one_hot_output[0][target_class] = 1
        output.backward(gradient=one_hot_output, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        
        # Global Average Pooling for weights
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted sum of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        # ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        return cam

def save_heatmap(cam, original_image_path, save_path):
    # Read original image
    img = cv2.imread(original_image_path)
    img = cv2.resize(img, (224, 224))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    
    # Superimpose
    superimposed_img = heatmap * 0.4 + img
    
    # Save
    cv2.imwrite(save_path, superimposed_img)
