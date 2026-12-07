Training Params:
```
lr = 0.00003
epochs = 50
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
```

Quick Training Stats
```
Min Train Loss:     0.11869086184461954
Max Train Acc:      96.27938034188034
Min Validation Loss: 0.22138758411165327
Max Validation Acc:  93.22916666666667


Final Train Loss:     0.11869086184461954
Final Train Acc:      96.27938034188034
Final Validation Loss: 0.22210771881509572
Final Validation Acc:  93.2051282051282
```

Code:
```
class MinimalModel(nn.Module):
    def __init__(self, output_features):
        super(MinimalModel, self).__init__()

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
```