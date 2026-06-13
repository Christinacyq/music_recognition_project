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

    # Plot Training Loss
    plt.figure(figsize=(10, 5))
    plt.plot(metrics['Epoch'], metrics['Train Loss'], marker='o', label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Per Epoch')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, "train_loss.png"))
    plt.close()

    # Plot Training and Test Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(metrics['Epoch'], metrics['Train Accuracy'], marker='o', label='Train Accuracy')
    plt.plot(metrics['Epoch'], metrics['Test Accuracy'], marker='o', label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Per Epoch')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, "train_test_accuracy.png"))
    plt.close()


def main():
    # Path to log file
    txt_path = "/workspace/ECS271/Projects/machine_learning_project/music_cnn_zheng/run/model_CNN3_2/log_model.txt"

    input_path = txt_path
    save_path = os.path.join("run/models")  # Save plots in the 'run/models' directory

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Plot and save figures
    plot_logs_fig(input_path, save_path)


if __name__ == "__main__":
    main()
