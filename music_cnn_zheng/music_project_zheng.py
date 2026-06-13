import os
import shutil
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils

import librosa.display
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

import torch.nn as nn
import torch.nn.functional as F

from CNN import Music1DCNN2, Music1DCNN1, Music1DCNN3, Music1DCNN5, Music1DCNN6, Music1DCNN7

from torch.optim.lr_scheduler import OneCycleLR, MultiStepLR

import random
import pdb

seeds = 999
def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set as {seed}")


def load_and_resample(file_path, target_sr=44000):
    y, sr = librosa.load(file_path, sr=target_sr)
    return y


def pad_audio(audio, target_length=1320000):
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))
    elif len(audio) > target_length:
        return audio[:target_length]
    return audio


def split_into_segments(audio, segment_length=44000*5): ##  We extracted a 5-second clip from the song
    num_segments = len(audio) // segment_length
    return [audio[i * segment_length : (i + 1) * segment_length] for i in range(num_segments)]

set_seed(seeds)

dataDir = []
fileList = []
data_rrot = "/dataset/music_data"
for file in os.listdir(data_rrot):
  t = split_into_segments(pad_audio(load_and_resample(os.path.join(data_rrot, file))))
  # print(f"{file}")
  fileList.append(file)
  dataDir.append(t)
  
dataDir_org = torch.tensor(dataDir)
print(dataDir_org.shape)
dataDir_re = dataDir_org.reshape(-1, 44000*5)
print(dataDir_re.shape)


num_index = 1320000 //44000*5
labels = [i // 6 for i in range(dataDir_re.shape[0])]
num_classes = len(labels)
print(f"num_classes: {num_classes}")



class MusicDataset(Dataset):
    # def __init__(self, data, labels, transform =  None):
    def __init__(self, data, labels):
        self.data = data.unsqueeze(1)
        self.labels = labels
        # self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        # if self.transform:
        #     sample = self.transform(sample)
        return sample, self.labels[idx]

    

# #dataLoaders
# transform = transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.5], std=[0.5])
# ])

music_dataset = MusicDataset(dataDir_re, labels)
print(f"music_dataset: {music_dataset.data.shape}")


# split
train_size = int(0.8 * len(music_dataset))
test_size = len(music_dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(music_dataset, [train_size, test_size])


batch_size = 5
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(fileList)

print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
num_classes = len(set(encoded_labels))


# Define the model
# model = Music1DCNN3(num_classes)
# model = Music1DCNN6(num_classes)
# model = Music1DCNN7(num_classes)
model = torch.load("run/models_CNN3_6/best_model.pth")

for name, param in model.named_parameters():
    print(f"Parameter: {name}, Shape: {param.shape}")

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")

model = model.to(device)

# # Initialize
# def initialize_weights(m):
#     if isinstance(m, torch.nn.Linear) or isinstance(m, torch.nn.Conv1d):
#         torch.nn.init.xavier_uniform_(m.weight)
#         if m.bias is not None:
#             torch.nn.init.zeros_(m.bias)

# model.apply(initialize_weights)


# Define optimizer and loss function
criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001) 
# optimizer = optim.Adam(model.parameters(), lr=0.1)
# optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
# optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
# optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
# optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)
# optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)


# define learning rate rules
epochs = 100
# epochs = 200
steps_per_epoch = len(train_loader)

# milestones = [30, 60, 90]
# scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

scheduler = OneCycleLR(
    optimizer,
    max_lr= 0.1,  #  the maximum learning rate
    epochs= epochs,
    steps_per_epoch = steps_per_epoch,
    anneal_strategy='cos',  # 'cos' or 'linear' 
)

train_losses = []
train_accuracies = []
test_losses = []
test_accuracies = []
best_test_accuracy = 0 

# ------------------------------Training loop------------------------#
# epochs = 100

if not os.path.exists("run/models_CNN3_13"):
    os.makedirs("run/models_CNN3_13")

with open("run/models_CNN3_13/log_model.txt", "w") as f:
    for epoch in range(epochs):
        # Training phase
        model.train()  # Set the model to training mode
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            # print(inputs.shape)
            # print(labels.shape)
            # Move inputs and labels to the GPU
            inputs, labels = inputs.to(device), labels.to(device)
            # print(inputs.shape)

            # Ensure inputs are float tensors
            inputs = inputs.float()

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)

            # Compute loss
            # pdb.set_trace()
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Accumulate loss
            running_loss += loss.item()

            # Compute accuracy
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        # Calculate average loss and accuracy for the epoch
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total

        # Store metrics
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        # Testing phase
        model.eval()  # Set the model to evaluation mode
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():  # Disable gradient computation for testing
            for inputs, labels in test_loader:

                # Move inputs and labels to the GPU
                inputs, labels = inputs.to(device), labels.to(device)

                # Ensure inputs are float tensors
                inputs = inputs.float()

                # Forward pass
                outputs = model(inputs)

                # Compute accuracy
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        test_accuracy = correct / total

        # Store metrics
        test_accuracies.append(test_accuracy)

        print(f"Epoch {epoch+1}/{epochs}, "
            f"Train Loss: {epoch_loss:.4f}, Train Accuracy: {epoch_accuracy:.4f}, "
            f"Test Accuracy: {test_accuracy:.4f}")

        f.write(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_losses[epoch]:.4f}, "
                f"Train Accuracy: {train_accuracies[epoch]:.4f}, "
                f"Test Accuracy: {test_accuracies[epoch]:.4f}\n")

        if test_accuracy >= best_test_accuracy:
            best_test_accuracy = test_accuracy

            torch.save(model, "run/models_CNN3_13/best_model.pth")

            with open("run/models_CNN3_13/log_best_test.txt", "w") as f1:
                f1.write(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_losses[epoch]:.4f}, "
                        f"Train Accuracy: {train_accuracies[epoch]:.4f}, "
                        f"Test Accuracy: {test_accuracies[epoch]:.4f}\n")


# Plot Loss
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, marker='o', label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Per Epoch')
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig("run/models_CNN3_13/train_loss.png")
plt.close()

# Plot Accuracy
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_accuracies, marker='o', label='Train Accuracy')
plt.plot(range(1, epochs + 1), test_accuracies, marker='o', label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Per Epoch')
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig("run/models_CNN3_13/train_test_accuracy.png")
plt.close()

# Ensure the model is on the GPU

model = torch.load("run/models_CNN3_13/best_model.pth")
model = model.to(device)

# Set model to evaluation mode
model.eval()

# Initialize counters for accuracy
correct = 0
total = 0

# No gradient computation for evaluation
with torch.no_grad():
    for inputs, labels in test_loader:
        # Move inputs and labels to the GPU
        inputs, labels = inputs.to(device).float(), labels.to(device)

        # Forward pass
        outputs = model(inputs)

        # Get predicted class
        _, predicted = torch.max(outputs, 1)

        # Update counters
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Calculate accuracy
accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")


