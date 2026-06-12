import matplotlib.pyplot as plt
import os

# Sample training and validation accuracy data across 10 epochs
epochs = list(range(1, 11))
training_accuracy = [0.65, 0.75, 0.82, 0.88, 0.91, 0.93, 0.95, 0.96, 0.97, 0.98]
validation_accuracy = [0.63, 0.72, 0.79, 0.85, 0.88, 0.90, 0.91, 0.92, 0.92, 0.93]

def generate_graph():
    # Create outputs directory if it doesn't exist
    os.makedirs('outputs', exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Plot training and validation accuracy
    plt.plot(epochs, training_accuracy, label='Training Accuracy', marker='o', color='blue')
    plt.plot(epochs, validation_accuracy, label='Validation Accuracy', marker='x', color='green')
    
    # Set titles and labels
    plt.title('Model Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    
    # Grid and legend
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Save the plot
    output_path = os.path.join('outputs', 'training_validation_accuracy.png')
    plt.savefig(output_path, dpi=300)
    print(f"Graph successfully saved to {output_path}")
    
    plt.close()

if __name__ == '__main__':
    generate_graph()
