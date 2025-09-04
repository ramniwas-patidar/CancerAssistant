import torch

class DataProcessing(torch.nn.Module):   # ✅ inherits from nn.Module

    def __init__(self, x):
        self.weights = torch.randn(x.shape[1], 1, requires_grad=True, dtype=torch.float32)
        self.bias = torch.randn(1, requires_grad=True, dtype=torch.float32)
        
     
    def forward(self, x):
        z = torch.matmul(x, self.weights) + self.bias # linear transformation
        y_pred = torch.sigmoid(z) # activation function sigmoid
        return y_pred