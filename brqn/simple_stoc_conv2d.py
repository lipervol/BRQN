from .utils import *
from .simple_stoc_linear import SimpleStocLinear
import torch
import torch.nn as nn
import torch.nn.functional as F


# Convolutional layer with stochastic weights(Simple Version without partitioning and DFA)
class SimpleStocConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, mean, std, unit_size, input_quan_nbit=4):
        super().__init__()
        # Attribute Definition
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.mean = mean
        self.std = std
        self.unit_size = unit_size
        self.input_quan_nbit = input_quan_nbit
        # The hidden linear layer that processes the unfolded input patches
        self.hidden_layer = SimpleStocLinear(in_channels * kernel_size * kernel_size, out_channels, mean, std, unit_size, input_quan_nbit)
    
    # Unfold the input feature map into patches corresponding to convolutional receptive fields
    def _input_unfold(self, x):
        b, c, h, w = x.shape
        x_unfold = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        x_unfold = x_unfold.view(b, c * self.kernel_size * self.kernel_size, -1)
        x_unfold = x_unfold.permute(0, 2, 1)
        
        return x_unfold

    def forward(self, x):
        x_unfold = self._input_unfold(x)
        b, n, _ = x_unfold.shape
        x_unfold = x_unfold.reshape(b * n, -1)
        y = self.hidden_layer(x_unfold)
        y = y.view(b, n, self.out_channels)
        h_out = (x.shape[2] + 2 * self.padding - self.kernel_size) // self.stride + 1
        w_out = (x.shape[3] + 2 * self.padding - self.kernel_size) // self.stride + 1
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(b, self.out_channels, h_out, w_out)
        
        return y
