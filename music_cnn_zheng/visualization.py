import os
from matplotlib import pyplot as plt


def plot_logs_fig(input_path, save_path):
    # Initialize dictionary to store metrics
    metrics = {}

    with open(input_path, 'r') as f:
        contents = f.readlines()

        # Parse log lines
        for line in contents:
            # Split the line into components
            parts = line.strip().split(", ")
            epoch_info = parts[0].split(" ")[1]  # Extract epoch number
            epoch = int(epoch_info.split("/")[0])
            
            # Extract metrics from the line
            train_loss = float(parts[1].split(": ")[1])
            train_accuracy = float(parts[2].split(": ")[1])
            test_accuracy = float(parts[3].split(": ")[1])

            # Append to the metrics dictionary
            if 'Epoch' not in metrics:
                metrics['Epoch'] = []
            metrics['Epoch'].append(epoch)

            if 'Train Loss' not in metrics:
                metrics['Train Loss'] = []
            metrics['Train Loss'].append(train_loss)

            if 'Train Accuracy' not in metrics:
                metrics['Train Accuracy'] = []
            metrics['Train Accuracy'].append(train_accuracy)

            if 'Test Accuracy' not in metrics:
                metrics['Test Accuracy'] = []
            metrics['Test Accuracy'].append(test_accuracy)

    # Plot the metrics
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Train Loss
    axes[0].plot(metrics['Epoch'], metrics['Train Loss'], label="Train Loss", marker='o', color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title("Train Loss")
    axes[0].legend()

    # Train Accuracy
    axes[1].plot(metrics['Epoch'], metrics['Train Accuracy'], label="Train Accuracy", marker='s', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title("Train Accuracy")
    axes[1].legend()

    # Test Accuracy
    axes[2].plot(metrics['Epoch'], metrics['Test Accuracy'], label="Test Accuracy", marker='^', color='red')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy')
    axes[2].set_title("Test Accuracy")
    axes[2].legend()

    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(os.path.join(save_path, "metrics_subplots.png"))


def main():
    # Path to log file
    txt_path = "/workspace/ECS271/Projects/machine_learning_project/music_cnn_zheng/run/model_CNN3_2/log_model.txt"

    input_path = txt_path
    save_path = input_path.replace(".txt", "")

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Plot and save figures
    plot_logs_fig(input_path, save_path)


if __name__ == "__main__":
    main()
