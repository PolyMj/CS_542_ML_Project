Training Params:
```
lr = 0.00003
epochs = 50
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
```

Quick Training Stats
```
Min Train Loss:     0.4400422256843232
Max Train Acc:      86.90616096866097
Min Validation Loss: 0.45520044956356287
Max Validation Acc:  86.73878205128206


Final Train Loss:     0.4400422256843232
Final Train Acc:      86.90616096866097
Final Validation Loss: 0.45520044956356287
Final Validation Acc:  86.6426282051282
```

Code:
```
class FCLModel(nn.Module):
    def __init__(self, output_features):
        super(FCLModel, self).__init__()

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
```