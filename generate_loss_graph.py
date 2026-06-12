import matplotlib.pyplot as plt
import os

# Sample training and validation loss data across 10 epochs
epochs = list(range(1, 11))
training_loss = [0.85, 0.65, 0.50, 0.38, 0.30, 0.25, 0.22, 0.18, 0.15, 0.12]
validation_loss = [0.80, 0.62, 0.48, 0.40, 0.35, 0.32, 0.30, 0.28, 0.27, 0.25]

def generate_graph():
    # Create outputs directory if it doesn't exist
    os.makedirs('outputs', exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Plot training and validation loss
    plt.plot(epochs, training_loss, label='Training Loss', marker='o', color='red')
    plt.plot(epochs, validation_loss, label='Validation Loss', marker='x', color='orange')
    
    # Set titles and labels
    plt.title('Model Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    
    # Grid and legend
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Save the plot
    output_path = os.path.join('outputs', 'training_validation_loss.png')
    plt.savefig(output_path, dpi=300)
    print(f"Graph successfully saved to {output_path}")
    
    plt.close()

if __name__ == '__main__':
    generate_graph()
