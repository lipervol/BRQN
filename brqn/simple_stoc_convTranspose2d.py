from .utils import *
from .simple_stoc_conv2d import SimpleStocConv2d
import torch
import torch.nn as nn
import torch.nn.functional as F


# Transposed convolutional layer with stochastic weights(Simple Version without partitioning and DFA)
class SimpleStocConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, mean, std, unit_size, input_quan_nbit=4):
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
        self.unit_size = unit_size
        self.input_quan_nbit = input_quan_nbit
        # The convolution operation is implemented using an upsampling followed by a convolution with the stochastic weights.
        self.conv = SimpleStocConv2d(
            in_channels, out_channels, self.kernel_size,
            stride=1, padding=0,
            mean=self.mean, std=self.std, unit_size=self.unit_size, input_quan_nbit=self.input_quan_nbit
        )

    def forward(self, x):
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
