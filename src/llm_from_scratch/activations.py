import torch
import torch.nn as nn 
from torch.nn import functionnal as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
