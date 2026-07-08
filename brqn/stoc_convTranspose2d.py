from .utils import *
from .stoc_conv2d import StocConv2d
import torch
import torch.nn as nn
import torch.nn.functional as F


# Transposed convolutional layer with stochastic weights implemented using an upsampling followed by a convolution with the stochastic weights.
class StocConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, mean, std, partition_limits=(16, 8), merge_rate=1.0, regen_partitions_thresholds=(0.01, 0.01), input_quan_nbit=4, weight_quan_nbit=1, partitions_drop_rate=0.1, DFA_rank=32):
        super().__init__()
        # Attribute Definition
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.mean = mean
        self.std = std
        self.partition_limits = partition_limits
        self.merge_rate = merge_rate
        self.regen_partitions_thresholds = regen_partitions_thresholds
        self.input_quan_nbit = input_quan_nbit
        self.weight_quan_nbit = weight_quan_nbit
        self.partitions_drop_rate = partitions_drop_rate
        # The convolution operation is implemented using an upsampling followed by a convolution with the stochastic weights.
        self.conv = StocConv2d(
            in_channels, 
            out_channels, 
            kernel_size,
            1, 
            0,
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
    
    # Set gradient enabled state for the convolutional layer based on the flags to control training behavior.
    def _set_grad_enabled(self):
        self.conv.frozen_all = self.frozen_all
        self.conv.frozen_payload = self.frozen_payload
        self.conv.frozen_weights_para = self.frozen_weights_para

    def forward(self, x):
        self._set_grad_enabled()
        
        N, C, H, W = x.shape
        kH, kW = self.kernel_size, self.kernel_size
        sH, sW = self.stride, self.stride
        pH, pW = self.padding, self.padding
        oH, oW = self.output_padding, self.output_padding

        H_out = (H - 1) * sH - 2 * pH + (kH - 1) + oH + 1
        W_out = (W - 1) * sW - 2 * pW + (kW - 1) + oW + 1

        H_up = H_out + (kH - 1)
        W_up = W_out + (kW - 1)

        x_up = F.interpolate(x, size=(H_up, W_up), mode='bilinear', align_corners=False)
        y = self.conv(x_up)

        return y
