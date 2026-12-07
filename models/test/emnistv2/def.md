Training Params:
```
lr = 0.00003
epochs = 50
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
```

Quick Training Stats
```
Min Train Loss:     0.07654027858526151
Max Train Acc:      96.92930911680912
Min Validation Loss: 0.16091893869452178
Max Validation Acc:  95.0400641025641


Final Train Loss:     0.07654027858526151
Final Train Acc:      96.92930911680912
Final Validation Loss: 0.17249502782942727
Final Validation Acc:  94.9599358974359
```

Final Results:
```
Accuracy: 0.9455288461538461
Precision: 0.946026462070593
Recall: 0.9455288461538461
F1: 0.9455883591406458
```

Code:
```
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
```