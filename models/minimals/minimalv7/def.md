Training Params:
```
lr = 0.00003
epochs = 50
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
```

Quick Training Stats
```
Min Train Loss:     0.1722997355195256
Max Train Acc:      94.64387464387464
Min Validation Loss: 0.2539374417392537
Max Validation Acc:  92.09134615384616


Final Train Loss:     0.1722997355195256
Final Train Acc:      94.64387464387464
Final Validation Loss: 0.2539374417392537
Final Validation Acc:  92.09134615384616
```

Final Results:
```
Accuracy: 0.9172596153846154
Precision: 0.9176526929441463
Recall: 0.9172596153846154
F1: 0.91733607980099
```

Code:
```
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
```