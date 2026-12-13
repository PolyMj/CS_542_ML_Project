import models
import old_models

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import random
import numpy as np
import matplotlib.pyplot as plt

import os


# Check torch device
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

devicename = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {devicename.upper()} device")

ds_root = './data'

MODEL_PATH = "models/analysis/"

new_model_list = [
    (MODEL_PATH + "test/emnistv2", models.TestModel), 
    (MODEL_PATH + "minimals/minimalv7", models.MinimalModel), 
    (MODEL_PATH + "fcl/fclv2", models.FCLModel),
]

old_model_list = [
    (MODEL_PATH + "test/emnistv1", old_models.TestModel_v1),
    (MODEL_PATH + "minimals/minimalv1", old_models.MinimalModel_v1),
    (MODEL_PATH + "minimals/minimalv2", old_models.MinimalModel_v2),
    (MODEL_PATH + "minimals/minimalv3", old_models.MinimalModel_v3),
    (MODEL_PATH + "minimals/minimalv4", old_models.MinimalModel_v4),
    (MODEL_PATH + "minimals/minimalv5", old_models.MinimalModel_v5),
    (MODEL_PATH + "minimals/minimalv6", old_models.MinimalModel_v6),
    (MODEL_PATH + "fcl/fclv1", old_models.FCLModel_v1),
]

model_list = new_model_list

def output_train_results(output_path, train_results, validation_results):
    if not os.path.isdir(output_path):
        os.makedirs(output_path)

    res_file = open(output_path+"/training.txt", "w")

    res_file.write(
    f"""AGGREGATE:
        Final Train Loss:      {train_results[-1][0]}
        Final Train Acc:       {train_results[-1][1]}
        Final Validation Loss: {validation_results[-1][0]}
        Final Validation Acc:  {validation_results[-1][1]}
        
        Min Train Loss:        {min(t[0] for t in train_results)}
        Max Train Acc:         {max(t[1] for t in train_results)}
        Min Validation Loss:   {min(t[0] for t in validation_results)}
        Max Validation Acc:    {max(t[1] for t in validation_results)}
    """
    )

    # Write losses/accuracies to file
    res_file.write("\n")
    res_file.write(",------------,------------,------------,------------,\n")
    res_file.write("| VAL_LOSS   | VAL_ACC    | TRAIN_LOSS | TRAIN_ACC  |\n")
    res_file.write("|------------|------------|------------|------------|\n")
    for i in range(len(train_results)):
        res_file.write(
            "| {:10.6f} | {:10.6f} | {:10.6f} | {:10.6f} |\n".format(
                validation_results[i][0],
                validation_results[i][1],
                train_results[i][0],
                train_results[i][1],
            )
        )
    res_file.write("'------------'------------'------------'------------'\n")
    res_file.close()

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
    plt.savefig(output_path + "/training_figure.png")

def train_model(output_path, device, mclass, num_outputs, train_dloader, val_dloader):
    model = mclass(num_outputs)
    model.to(devicename)

    lr = 0.00003
    epochs = 50
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    train_results = []
    val_results = []

    for epoch in range(epochs):
        print(f"Epoch {epoch}")
        
        train_metrics = models.train_function(model, train_dloader, loss_fn, optimizer, devicename)
        train_loss = train_metrics["loss"]
        train_accuracy = train_metrics["accuracy"]
        train_results.append((train_loss, train_accuracy))

        val_metrics = models.test_function(model, val_dloader, loss_fn, devicename)
        val_loss = val_metrics["loss"]
        val_accuracy = val_metrics["accuracy"]
        val_results.append((val_loss, val_accuracy))

        print(f"""
        Train Loss:      {train_loss}
        Train Acc:       {train_accuracy}
        Validation Loss: {val_loss}
        Validation Acc:  {val_accuracy}
        """)
    
    output_train_results(output_path, train_results, val_results)
    torch.save(model.state_dict(), output_path + "/model.pth")
    pass

def test_model(io_path, device, mclass, test_classes, dloader, results_file="testing.txt"):
    # Load model
    model = mclass(len(test_classes))
    model.load_state_dict(torch.load(io_path + "/model.pth"))
    loss_fn = torch.nn.CrossEntropyLoss()
    
    # Get results
    test_metrics = models.test_function(model, dloader, loss_fn, device)
    loss = test_metrics["loss"]
    acc = test_metrics["accuracy"]
    prec = test_metrics["precision"]
    recall = test_metrics["recall"]
    f1 = test_metrics["f1"]

    # Write results
    res_file = open(io_path+"/"+results_file, "w")
    res_file.write(f"Final Test Loss:  {loss}\nAccuracy:  {acc}\nPrecision: {prec}\nRecall:    {recall}\nF1 Score:  {f1}")
    res_file.close()
    
    # Plot test accuracy of each class
    cmat = test_metrics["cmat"]
    per_class_acc = cmat.diagonal() / cmat.sum(axis=1) * 100
    order = np.argsort(per_class_acc)
    
    # bar graph
    plt.figure(figsize=(12, 6))
    plt.barh(np.array(test_classes[1:])[order], per_class_acc[order])
    plt.axvline(np.mean(per_class_acc), linestyle="--", label=f"Mean: {np.mean(per_class_acc):.1f}%")
    plt.xlabel("Test Accuracy (%)")
    plt.title("EMNIST Per-Class Test Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(io_path + "/test_figure.png")


def main():
    emnist_split = 'letters'
    batch_size = 196
    transform = transforms.ToTensor()

    # https://docs.pytorch.org/vision/main/generated/datasets.EMNIST.html
    emnist_train_full = datasets.EMNIST(
        download=True, 
        root=ds_root, 
        transform=transform, 
        split=emnist_split,
        train=True
    )
    emnist_test = datasets.EMNIST(
        download=True,
        root=ds_root, 
        transform=transform, 
        split=emnist_split,
        train=False
    )
    
    # Get split sizes
    train_size = int(0.9 * len(emnist_train_full))
    val_size = len(emnist_train_full) - train_size

    # Split dataset
    emnist_train, emnist_val = random_split(
        emnist_train_full,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create DataLoaders
    train_loader = DataLoader(emnist_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(emnist_val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(emnist_test, batch_size=batch_size, shuffle=False)

    num_classes = len(emnist_train_full.classes)
    test_classes = emnist_test.classes

    for m in model_list:
        print(f"\nTRAINING {m[0]}...\n")
        train_model(m[0], devicename, m[1], num_classes, train_loader, val_loader)

        print(f"\nTESTING {m[0]}...\n")
        test_model(m[0], devicename, m[1], test_classes, test_loader)



if __name__ == "__main__":
    main()