import torch
from torch import nn
import numpy as np


class FCLModel_v1(nn.Module):
    def __init__(self, output_features):
        super(FCLModel_v1, self).__init__()

        self.layers = nn.Sequential(
            nn.Flatten(),

            nn.Linear(28*28, 192+2*output_features),
            nn.ReLU(),

            nn.Linear(192+2*output_features, 64+output_features),
            nn.ReLU(),

            nn.Linear(64+output_features, output_features)
        )

    def forward(self, x):
        return self.layers(x)


class MinimalModel_v1(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v1, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1) # 16x28^2
        self.norm1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, groups=1) # 32x14^2
        self.norm2 = nn.BatchNorm2d(32)
        
        self.conv3 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, groups=1) # 48x14^2
        self.norm3 = nn.BatchNorm2d(48)

        finalcsize = 48*7*7
        fclsize1 = int((finalcsize-output_features) / 4) + output_features
        fclsize2 = int((fclsize1-output_features) / 2) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, fclsize2)
        self.fcl3 = nn.Linear(fclsize2, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)
        
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        x = self.fc_activation(x)
        
        x = self.fcl3(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class MinimalModel_v2(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v2, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1) # 16x28^2
        self.norm1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, groups=1) # 32x14^2
        self.norm2 = nn.BatchNorm2d(32)
        
        self.conv3 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, groups=1) # 48x7^2
        self.norm3 = nn.BatchNorm2d(48)

        finalcsize = 48*7*7
        fclsize1 = int((finalcsize-output_features) / 6) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)
        
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class MinimalModel_v3(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v3, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1) # 24x14^2
        self.norm1 = nn.BatchNorm2d(24)
        
        self.conv2 = nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, groups=1) # 40x7^2
        self.norm2 = nn.BatchNorm2d(40)

        finalcsize = 40*7*7
        fclsize1 = int(finalcsize / 6) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class MinimalModel_v4(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v4, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1) # 16x14^2
        self.norm1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, groups=1) # 32x7^2
        self.norm2 = nn.BatchNorm2d(32)

        finalcsize = 32*7*7
        fclsize1 = int(finalcsize / 4) + 3*output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class MinimalModel_v5(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v5, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1) # 16x14^2
        self.norm1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, groups=1) # 32x7^2
        self.norm2 = nn.BatchNorm2d(32)

        finalcsize = 32*7*7
        fclsize1 = int(finalcsize / 10) + 2*output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class MinimalModel_v6(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel_v6, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1) # 24x14^2
        self.norm1 = nn.BatchNorm2d(24)

        finalcsize = 24*14*14
        fclsize1 = int(finalcsize / 10) + 2*output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x


class TestModel_v1(nn.Module):
    def __init__(self, output_features):
        super(TestModel_v1, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1) # 16x28^2
        self.norm1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(16, 40, kernel_size=3, stride=2, padding=1, groups=1) # 40x14^2
        self.norm2 = nn.BatchNorm2d(40)
        
        self.conv3 = nn.Conv2d(40, 64, kernel_size=3, stride=1, padding=1, groups=1) # 64x14^2
        self.norm3 = nn.BatchNorm2d(64)
        
        self.conv4 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1) # 96x7^2
        self.norm4 = nn.BatchNorm2d(96)

        finalcsize = 96*7*7
        fclsize1 = int((finalcsize-output_features) / 4) + output_features
        fclsize2 = int((fclsize1-output_features) / 2) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, fclsize2)
        self.fcl3 = nn.Linear(fclsize2, output_features)

        self.flatten = nn.Flatten()

        self.conv_activation = nn.ReLU()
        self.fc_activation = nn.ReLU()
        self.final_activation = None

    
    def forward(self, x, classify=True):
        x = self.norm0(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv_activation(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)
        
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.conv_activation(x)
        
        x = self.conv4(x)
        x = self.norm4(x)
        x = self.conv_activation(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        
        x = self.fcl2(x)
        x = self.fc_activation(x)
        
        x = self.fcl3(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x