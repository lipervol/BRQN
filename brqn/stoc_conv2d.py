from .utils import *
from .stoc_linear import StocLinear
import torch
import torch.nn as nn
import torch.nn.functional as F


# Convolutional layer with stochastic weights
class StocConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, mean, std, partition_limits=(16, 8), merge_rate=(2.0, 1.0), regen_partitions_thresholds=(0.01, 0.01), input_quan_nbit=4, weight_quan_nbit=1, partitions_drop_rate=0.1, DFA_rank=32, chunk_B=2048):
        super().__init__()
        # Attribute Definition
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.mean = mean
        self.std = std
        self.partition_limits = partition_limits
        self.merge_rate = merge_rate
        self.regen_partitions_thresholds = regen_partitions_thresholds
        self.input_quan_nbit = input_quan_nbit
        self.weight_quan_nbit = weight_quan_nbit
        self.partitions_drop_rate = partitions_drop_rate
        self.chunk_B = chunk_B
        # The convolution operation is implemented using an im2col transformation followed by a matrix multiplication with the stochastic weights.
        self.hidden_layer = StocLinear(
            in_channels * kernel_size * kernel_size, 
            out_channels, 
            mean, 
            std, 
            partition_limits, 
            merge_rate, 
            regen_partitions_thresholds, 
            input_quan_nbit, 
            weight_quan_nbit,
            partitions_drop_rate,
            DFA_rank,
        )
        # Frozen state flags
        self.frozen_all = False
        self.frozen_payload = False
        self.frozen_weights_para = False
        
    # Unfold the input feature maps into columns corresponding to the convolutional kernel positions.
    def _input_unfold(self, x):
        b, c, h, w = x.shape
        x_unfold = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        x_unfold = x_unfold.view(b, c * self.kernel_size * self.kernel_size, -1)
        x_unfold = x_unfold.permute(0, 2, 1)
        
        return x_unfold
    
    # Set gradient enabled state for the hidden linear layer based on the flags to control training behavior.
    def _set_grad_enabled(self):
        self.hidden_layer.frozen_all = self.frozen_all
        self.hidden_layer.frozen_payload = self.frozen_payload
        self.hidden_layer.frozen_weights_para = self.frozen_weights_para

    def forward(self, x):
        self._set_grad_enabled()

        x_unfold = self._input_unfold(x)
        B, N, Cin = x_unfold.shape
        x_flat = x_unfold.reshape(B * N, Cin)

        Cout = self.out_channels
        y_flat = torch.empty(B * N, Cout, device=x.device, dtype=x.dtype)
        for start in range(0, B * N, self.chunk_B):
            end = min(start + self.chunk_B, B * N)
            y_flat[start:end] = self.hidden_layer(x_flat[start:end], regen_weights=(start==0))
            
        y = y_flat.view(B, N, Cout)
        h_out = (x.shape[2] + 2 * self.padding - self.kernel_size) // self.stride + 1
        w_out = (x.shape[3] + 2 * self.padding - self.kernel_size) // self.stride + 1
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(B, Cout, h_out, w_out)
        return y
