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
import torch.nn.functional as F


class Music1DCNN1(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN1, self).__init__()

        self.features = nn.Sequential(
            # input is Z, going into a convolution
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Conv1d(128, 256, 3, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(True),            
            nn.Conv1d(256, 512, 3, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.AdaptiveAvgPool1d(1))
            
        self.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(True),
                nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  
        x = self.classifier(x)
        return x

    
    

class Music1DCNN2(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN2, self).__init__()

        self.features = nn.Sequential(
            # input is Z, going into a convolution
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),           
            nn.AdaptiveAvgPool1d(1))
            
        self.classifier = nn.Sequential(
                nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  
        x = self.classifier(x) 
        return x
    

    

class ResBlock(nn.Module):
    
    def __init__(self, in_size:int, hidden_size:int, out_size:int, padding = "same"):
        super().__init__()
        self.conv1 = nn.Conv1d(in_size, hidden_size, kernel_size = 3, padding = padding)
        self.conv2 = nn.Conv1d(hidden_size, out_size, kernel_size = 3, padding = padding)
        self.batchnorm1 = nn.BatchNorm1d(hidden_size)
        self.batchnorm2 = nn.BatchNorm1d(out_size)
    
    def convblock(self, x):
        x = F.relu(self.batchnorm1(self.conv1(x)))
        x = F.relu(self.batchnorm2(self.conv2(x)))
        return x
    
    def forward(self, x): return x + self.convblock(x) # skip connection

class Music1DCNN3(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN3, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            ResBlock(32, 8, 32, 1),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            ResBlock(64, 16, 64, 1),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            ResBlock(128,32,128,1),           
            nn.AdaptiveAvgPool1d(1))
            
        self.classifier = nn.Sequential(
                nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  
        x = self.classifier(x) 
        return x
    

class Music1DCNN4(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN2, self).__init__()

        self.features = nn.Sequential(
            # input is Z, going into a convolution
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(True),           
            nn.AdaptiveAvgPool1d(1))
            
        self.classifier = nn.Sequential(
                nn.Linear(128, 32),
                nn.ReLU(True),
                nn.Linear(32, num_classes)
        )


        
    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  
        x = self.classifier(x) 
        return x
    


class Music1DCNN5(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN5, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            ResBlock(32, 8, 32, 1),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            ResBlock(64, 16, 64, 1),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            ResBlock(128,32,128,1),           
            nn.AdaptiveAvgPool1d(1))
            
        self.classifier = nn.Sequential(
                nn.Linear(128, 32),
                nn.ReLU(True),
                nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  
        x = self.classifier(x) 
        return x
    


class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, width = x.size()

        # Compute query, key, value
        query = self.query(x).view(batch_size, -1, width).permute(0, 2, 1)  # B x W x C/8
        key = self.key(x).view(batch_size, -1, width)  # B x C/8 x W
        value = self.value(x).view(batch_size, -1, width)  # B x C x W

        # Attention map
        attention = torch.bmm(query, key)  # B x W x W
        attention = torch.softmax(attention, dim=-1)

        # Weighted value
        out = torch.bmm(value, attention.permute(0, 2, 1))  # B x C x W
        out = out.view(batch_size, channels, width)

        # Combine with input
        out = self.gamma * out + x
        return out

class Music1DCNN6(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN6, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            ResBlock(32, 8, 32, 1),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            ResBlock(64, 16, 64, 1),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            ResBlock(128, 32, 128, 1),
            nn.AdaptiveAvgPool1d(1),
            SelfAttention(128)  #  Add Self-Attention Layer
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x) 
        return x
    



class SelfAttention1(nn.Module):
  def __init__(self, input_dim):
    super(SelfAttention1, self).__init__()
    self.input_dim = input_dim
    self.query = nn.Linear(input_dim, input_dim) # [batch_size, seq_length, input_dim]
    self.key = nn.Linear(input_dim, input_dim) # [batch_size, seq_length, input_dim]
    self.value = nn.Linear(input_dim, input_dim)
    self.softmax = nn.Softmax(dim=-1)
   
  def forward(self, x): # x.shape (batch_size, seq_length, input_dim)
    print(f"x shape: {x.shape}")
    
    # Compute query, key, and value
    x = x.squeeze(-1)  # Shape: (batch_size, seq_length)

    query = self.query(x)  
    key = self.key(x)      
    value = self.value(x)  
    print(query.shape)
    print(key.shape)
    print(value.shape)


    # Compute attention scores

    attention_scores = torch.bmm(query, key.transpose(1, 2))  
    attention_weights = self.softmax(attention_scores)  

    out = torch.bmm(attention_weights, value)  
    return out
  

class Music1DCNN7(nn.Module):
    def __init__(self, num_classes):
        super(Music1DCNN7, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, bias=False),
            nn.BatchNorm1d(32),
            ResBlock(32, 8, 32, 1),
            nn.Conv1d(32, 64, 3, 1, bias=False),
            nn.BatchNorm1d(64),
            ResBlock(64, 16, 64, 1),
            nn.Conv1d(64, 128, 3, 1, bias=False),
            nn.BatchNorm1d(128),
            ResBlock(128, 32, 128, 1),
            nn.AdaptiveAvgPool1d(1),
            SelfAttention1(128)  #  Add Self-Attention Layer
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)  
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x) 
        return x