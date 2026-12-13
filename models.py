import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def train_function(model, dataloader, loss_fn, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    print_every = int((len(dataloader) - 12) / 24) + 1

    for batch, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)

        y_pred = model(x)
        predicted = torch.argmax(y_pred.data, 1)
        loss = loss_fn(y_pred, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        correct += (predicted == y).sum().item()

        total += y.size(0)

        if batch % print_every == 0:
            print(".", end="", flush=True)
    print()

    total_loss = total_loss / total
    accuracy = correct / total

    return {
        "loss": total_loss,
        "accuracy": accuracy
    }

def test_function(model, dataloader, loss_fn, device):
    model.eval()
    model.to(device)

    num_batches = len(dataloader.dataset)
    test_loss = 0
    predictions = []
    actual = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            predicted = outputs.argmax(dim=1)
            
            test_loss += loss_fn(outputs, y).item() * x.size(0)

            predictions.extend(predicted.cpu().numpy())
            actual.extend(y.cpu().numpy())

    # Get results
    test_loss /= num_batches
    acc = accuracy_score(actual, predictions)
    prec = precision_score(actual, predictions, average='weighted')
    recall = recall_score(actual, predictions, average='weighted')
    f1 = f1_score(actual, predictions, average='weighted')
    cmat = confusion_matrix(actual, predictions)
    
    # Print results
    #print("Average loss:", test_loss)
    #print("Accuracy:", acc)
    #print("Precision:", prec)
    #print("Recall:", recall)
    #print("F1:", f1)
    #print("\nConfusion Matrix:")
    #print(cmat)
    
    return {
        "loss": test_loss, 
        "accuracy": acc, 
        "precision": prec, 
        "recall": recall, 
        "f1": f1, 
        "cmat": cmat, 
        "actual": actual, 
        "predictions": predictions
    }

# Old test function
'''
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

    loss = total_loss / total_losses

    accuracy = 100 * correct / total_acc

    return loss, accuracy
'''
# Plots training + validation loss and accuracy
def plot_train_results(train_results, validation_results):
    # Create figures
    fig, (axloss, axacc) = plt.subplots(1, 2, figsize=(12,5))    

    train_loss, train_accuracy = zip(*train_results)
    validation_loss, validation_accuracy = zip(*validation_results)
    epochs = range(len(train_results))

    # Plot losses
    axloss.plot(epochs, train_loss, label="Training")
    axloss.plot(epochs, validation_loss, label="Validation")
    axloss.set_title("Loss")
    axloss.set_xlabel("Epoch")
    axloss.set_ylabel("Loss")
    axloss.legend()
    axloss.grid(True)

    # Plot accuracies
    axacc.plot(epochs, train_accuracy, label="Training")
    axacc.plot(epochs, validation_accuracy, label="Validation")
    axacc.set_title("Accuracy")
    axacc.set_xlabel("Epoch")
    axacc.set_ylabel("Accuracy")
    axacc.legend()
    axacc.grid(True)

    plt.tight_layout()
    plt.show()

# Plots test accuracy of each class
def plot_test_results(test_metrics, classes):
    cmat = test_metrics["cmat"]
    per_class_acc = cmat.diagonal() / cmat.sum(axis=1) * 100
    order = np.argsort(per_class_acc)
    
    # Plot bar graph
    plt.figure(figsize=(12, 6))
    plt.barh(np.array(classes[1:])[order], per_class_acc[order])
    plt.axvline(np.mean(per_class_acc), linestyle="--", label=f"Mean: {np.mean(per_class_acc):.1f}%")
    plt.xlabel("Test Accuracy (%)")
    plt.title("EMNIST Per-Class Test Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()


class TestModel(nn.Module):
    def __init__(self, output_features):
        super(TestModel, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1) # 16x28^2
        self.norm1 = nn.BatchNorm2d(16)
        self.dropc1 = nn.Dropout(0.2)
        
        self.conv2 = nn.Conv2d(16, 40, kernel_size=3, stride=2, padding=1, groups=1) # 40x14^2
        self.norm2 = nn.BatchNorm2d(40)
        self.dropc2 = nn.Dropout(0.2)
        
        self.conv3 = nn.Conv2d(40, 64, kernel_size=3, stride=1, padding=1, groups=1) # 64x14^2
        self.norm3 = nn.BatchNorm2d(64)
        self.dropc3 = nn.Dropout(0.2)
        
        self.conv4 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1) # 96x7^2
        self.norm4 = nn.BatchNorm2d(96)
        self.dropc4 = nn.Dropout(0.1)

        finalcsize = 96*7*7
        fclsize1 = int((finalcsize-output_features) / 4) + output_features
        fclsize2 = int((fclsize1-output_features) / 2) + output_features
        
        self.fcl1 = nn.Linear(finalcsize, fclsize1)
        self.dropf1 = nn.Dropout(0.2)
        self.fcl2 = nn.Linear(fclsize1, fclsize2)
        self.dropf2 = nn.Dropout(0.1)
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
        x = self.dropc1(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.conv_activation(x)
        x = self.dropc2(x)
        
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.conv_activation(x)
        x = self.dropc3(x)
        
        x = self.conv4(x)
        x = self.norm4(x)
        x = self.conv_activation(x)
        x = self.dropc4(x)

        x = self.flatten(x)

        x = self.fcl1(x)
        x = self.fc_activation(x)
        x = self.dropf1(x)
        
        x = self.fcl2(x)
        x = self.fc_activation(x)
        x = self.dropf2(x)
        
        x = self.fcl3(x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x



class MinimalModel(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel, self).__init__()

        # CxHxW
        # 1x28^2

        self.norm0 = nn.BatchNorm2d(1)
        
        self.conv1 = nn.Conv2d(1, 24, kernel_size=5, stride=3, padding=1) # 24x9^2
        self.norm1 = nn.BatchNorm2d(24)

        finalcsize = 24*9*9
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

class FCLModel(nn.Module):
    def __init__(self, output_features):
        super(FCLModel, self).__init__()

        self.layers = nn.Sequential(
            nn.Flatten(),

            nn.Linear(28*28, 256+4*output_features),
            nn.ReLU(),

            nn.Linear(256+4*output_features, 192+2*output_features),
            nn.ReLU(),

            nn.Linear(192+2*output_features, 128+int(1.5*output_features)),
            nn.ReLU(),

            nn.Linear(128+int(1.5*output_features), output_features),
        )

    def forward(self, x):
        return self.layers(x)