import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import time
import os
from torch.cuda.amp import GradScaler, autocast

def main():
    # Configuration
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 5
    dataset_path = 'tb_dataset'
    train_dir = os.path.join(dataset_path, 'train')
    val_dir = os.path.join(dataset_path, 'val')
    model_save_path = 'tb_model_fp16.pth'

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cpu':
        print("Warning: CUDA is not available. Mixed precision training (AMP) requires a CUDA-capable GPU for performance benefits and GradScaler usage.")

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Check if dataset exists
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"Error: Dataset not found at {dataset_path}. Please ensure 'tb_dataset/train' and 'tb_dataset/val' exist.")
        # Create dummy directories for demonstration purposes if they don't exist
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        print(f"Created dummy directories at {dataset_path}. Please populate them with data.")
        return

    # Load datasets
    train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=transform)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Initialize model
    model = models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    # Adjust final layer for the number of classes in the dataset
    model.fc = nn.Linear(num_ftrs, len(train_dataset.classes))
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Mixed precision scaler
    scaler = GradScaler()

    # Training loop
    print("Starting training with Mixed Precision...")
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # Iterate over data.
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass with autocast
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            # Backward pass and optimize with scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    end_time = time.time()
    training_time = end_time - start_time
    print(f"Training finished in {training_time:.2f} seconds.")

    # Validation loop
    print("Starting validation...")
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Autocast for validation (optional)
            with autocast():
                outputs = model(images)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if total > 0:
        accuracy = 100 * correct / total
        print(f"Validation Accuracy: {accuracy:.2f}%")
    else:
        print("Validation set is empty.")

    # Save model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == '__main__':
    main()
