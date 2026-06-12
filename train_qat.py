
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from torch.quantization import QuantStub, DeQuantStub

def get_model_size(model_path):
    """Returns the size of the model file in MB"""
    size = os.path.getsize(model_path)
    return size / (1024 * 1024)

def fuse_model(model):
    """
    Fuses Conv+BN+ReLU and Conv+BN modules for ResNet-18.
    """
    # Fuse the first layer
    torch.quantization.fuse_modules(model, [['conv1', 'bn1', 'relu']], inplace=True)
    
    # Fuse BasicBlocks in layers
    for module in model.modules():
        if type(module).__name__ == "BasicBlock":
            torch.quantization.fuse_modules(module, [['conv1', 'bn1', 'relu'], ['conv2', 'bn2']], inplace=True)
            if module.downsample:
                torch.quantization.fuse_modules(module.downsample, [['0', '1']], inplace=True)
    return model

class QuantizedResNet18(nn.Module):
    def __init__(self, num_classes=2):
        super(QuantizedResNet18, self).__init__()
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        
        # Load pretrained ResNet18
        self.model = models.resnet18(pretrained=True)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x
    
    def fuse_model(self):
        # Fuse the internal ResNet model
        fuse_model(self.model)

def train_one_epoch(model, criterion, optimizer, train_loader, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if (i+1) % 10 == 0:
            print(f'Epoch [{epoch+1}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

            
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    epoch_time = time.time() - start_time
    
    print(f"Epoch [{epoch+1}] Complete. Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.2f}%, Time: {epoch_time:.2f}s")

def evaluate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    
    # Disable gradient calculation for evaluation
    with torch.no_grad():
        for i, (images, labels) in enumerate(val_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            
    return 100. * correct / total

def main():
    # 1. Configuration
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4 # Lower LR for fine-tuning
    NUM_EPOCHS = 5
    DATASET_PATH = 'tb_dataset'
    TRAIN_DIR = os.path.join(DATASET_PATH, 'train')
    VAL_DIR = os.path.join(DATASET_PATH, 'val')
    MODEL_SAVE_PATH = 'tb_model_int8.pth'
    
    # 2. Check Device (Force CPU for QAT as requested/standard for fbgemm simulation)
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # 3. Data Preparation
    if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
        print(f"Error: Dataset not found at {DATASET_PATH}. Please ensure 'tb_dataset/train' and 'tb_dataset/val' exist.")
        return

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
    val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    print(f"Classes: {train_dataset.classes}")
    
    # 4. Model Preparation
    print("Preparing model for QAT...")
    
    # Wrap ResNet in Quantized wrapper to handle QuantStub/DeQuantStub
    qat_model = QuantizedResNet18(num_classes=len(train_dataset.classes))
    qat_model.to(device)
    
    # Fuse modules
    qat_model.eval() # Fusion often requires eval mode
    qat_model.fuse_model()
    
    # Set QConfig
    qat_model.train() # prepare_qat requires model to be in training mode
    # 'fbgemm' is for x86 CPUs. 'qnnpack' would be for ARM (mobile).
    qat_model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    
    # Prepare for QAT
    torch.quantization.prepare_qat(qat_model, inplace=True)
    
    # 5. Training Loop
    print(f"Starting training for {NUM_EPOCHS} epochs...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(qat_model.parameters(), lr=LEARNING_RATE)
    
    start_train_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        train_one_epoch(qat_model, criterion, optimizer, train_loader, device, epoch)
        
        # Evaluate after each epoch (keeps observers updated)
        if (epoch + 1) % 1 == 0:
            val_acc = evaluate(qat_model, val_loader, device)
            print(f"Validation Accuracy after Epoch {epoch+1}: {val_acc:.2f}%")
            
    total_train_time = time.time() - start_train_time
    print(f"Total Training Time: {total_train_time:.2f}s")
    
    # 6. Conversion
    print("Converting model to INT8...")
    qat_model.cpu()
    qat_model.eval()
    
    # Convert to quantized model
    int8_model = torch.quantization.convert(qat_model, inplace=False)
    
    # Save model immediately after conversion to ensure we have it
    print(f"Saving quantized model to {MODEL_SAVE_PATH}...")
    torch.save(int8_model.state_dict(), MODEL_SAVE_PATH)
    q_size = get_model_size(MODEL_SAVE_PATH)
    print(f"Quantized Model Size: {q_size:.2f} MB")

    # 7. Evaluation
    print("Evaluating Quantized Model...")
    try:
        final_acc = evaluate(int8_model, val_loader, device='cpu')
        print(f"Final Quantized Model Accuracy: {final_acc:.2f}%")
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

    # 8. Comparison (Optional)
    fp16_path = 'tb_model_fp16.pth'
    if os.path.exists(fp16_path):
        fp16_size = get_model_size(fp16_path)
        print(f"FP16 Model Size: {fp16_size:.2f} MB")
        print(f"Size Reduction (vs FP16): {fp16_size / q_size:.2f}x")
    else:
        # Estimate FP32 size for ResNet18 (~45MB)
        print(f"Estimated FP32 Model Size: ~45.00 MB")
        print(f"Size Reduction (vs FP32): {45.0 / q_size:.2f}x")

if __name__ == '__main__':
    main()
