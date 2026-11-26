import torch
from torch import nn
import numpy as np

def train_function(model, dataloader, loss_fn, optimizer, device):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        y_pred = model(x)

        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()


        total_loss += loss.item() * x.size(0)

        predicted = torch.argmax(y_pred.data, 1)

        correct += (predicted == y).sum().item()

        total += y.size(0)

    total_loss = total_loss / total
    accuracy = 100 * correct / total

    print(f"Total loss: {total_loss}")
    print(f"Accuracy: {accuracy}%")

    return total_loss, accuracy


def test_function(model, dataloader, loss_fn, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total_acc = 0
    total_losses = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            y_pred = model(x)
            total_loss += loss_fn(y_pred, y).item()

            _, predicted = torch.max(y_pred.data, 1)

            correct += (predicted == y).sum().item()

            total_acc += y.size(0)
            total_losses += 1



    print(f"Accuracy: {100 * correct / total_acc}%")

    loss = total_loss / total_losses

    accuracy = 100 * correct / total_acc

    return loss, accuracy


class TestModel(nn.Module):
    def __init__(self, output_features):
        super(TestModel, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm1 = nn.BatchNorm2d(1)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1) # 16x28^2
        self.norm2 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1) # 32x14^2
        self.norm3 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 96, kernel_size=3, stride=1, padding=1) # 96x14^2
        self.norm4 = nn.BatchNorm2d(96)
        self.conv4 = nn.Conv2d(96, 72, kernel_size=3, stride=2, padding=1) # 72x7^2
        self.norm5 = nn.BatchNorm2d(72)
        self.conv5 = nn.Conv2d(72, 48, kernel_size=1, stride=1, padding=0) # 48x7^2
        self.norm6 = nn.BatchNorm2d(48)

        finalcsize = 48*7*7
        fclsize1 = int((finalcsize-output_features) / 4) + output_features
        fclsize2 = int((fclsize1-output_features) / 2) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.fcl2 = nn.Linear(fclsize1, fclsize2)
        self.fcl3 = nn.Linear(fclsize2, output_features)

        self.flatten = nn.Flatten()

    
    def forward(self, x, classify=True):
        x = self.norm1(x)
        x = self.conv1(x)

        x = self.norm2(x)
        x = self.conv2(x)

        x = self.norm3(x)
        x = self.conv3(x)

        x = self.norm4(x)
        x = self.conv4(x)

        x = self.norm5(x)
        x = self.conv5(x)
        x = self.norm6(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fcl2(x)
        x = self.fcl3(x)

        return x
