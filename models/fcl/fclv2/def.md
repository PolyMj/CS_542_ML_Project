Training Params:
```
lr = 0.00003
epochs = 50
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
```

Quick Training Stats
```
Min Train Loss:     0.31001544323168756
Max Train Acc:      90.32941595441595
Min Validation Loss: 0.3527217824012041
Max Validation Acc:  89.32692307692308


Final Train Loss:     0.31001544323168756
Final Train Acc:      90.32941595441595
Final Validation Loss: 0.3527217824012041
Final Validation Acc:  89.32692307692308
```

```
Accuracy: 0.8886057692307693
Precision: 0.8889242814122775
Recall: 0.8886057692307693
F1: 0.8884267496413495
```

Code:
```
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
```