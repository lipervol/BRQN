from .utils import *
import torch
import torch.nn as nn
import torch.nn.functional as F


# Linear layer with stochastic weights(Simple Version without partitioning and DFA)
class SimpleStocLinear(nn.Module):
    def __init__(self, in_features, out_features, mean, std, unit_size, input_quan_nbit=4):
        super().__init__()
        # Attribute Definition
        self.in_features, self.out_features = in_features, out_features
        self.mean = mean
        self.std = std
        self.unit_size = unit_size
        self.input_quan_nbit = input_quan_nbit
        self.mapGenModule_pos = nn.Parameter(torch.normal(0, 1, (in_features, out_features)))
        self.mapGenModule_neg = nn.Parameter(torch.normal(0, 1, (in_features, out_features)))
        self.stoc_weight_map_pos = None
        self.stoc_weight_map_neg = None
        self.weight_pos = None
        self.weight_neg = None
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
    
    # Weight Generation
    def _gen_weight(self):
        regen_map = self.training or (self.stoc_weight_map_pos is None) or (self.stoc_weight_map_neg is None)
        if regen_map:
            self.stoc_weight_map_pos = Binary.apply(self.mapGenModule_pos)
            self.stoc_weight_map_neg = Binary.apply(-1 * self.mapGenModule_neg)

        pos_noise = torch.normal(self.mean, self.std, self.stoc_weight_map_pos.shape, device=self.stoc_weight_map_pos.device)
        neg_noise = torch.normal(self.mean, self.std, self.stoc_weight_map_neg.shape, device=self.stoc_weight_map_neg.device)
        self.weight_pos = self.stoc_weight_map_pos * torch.clip(pos_noise, min=0)
        self.weight_neg = self.stoc_weight_map_neg * torch.clip(neg_noise, min=0)

    def forward(self, x):
        self._gen_weight()
        
        x = Quantize.apply(x, self.input_quan_nbit)
        if x.ndim != 2:
            x = x.view(x.shape[0], -1)

        b, in_features = x.shape
        m = (in_features + self.unit_size - 1) // self.unit_size
        pad_len = m * self.unit_size - in_features
        if pad_len > 0:
            x = F.pad(x, (0, pad_len))
            wpos = F.pad(self.weight_pos, (0, 0, 0, pad_len))
            wneg = F.pad(self.weight_neg, (0, 0, 0, pad_len))
        else:
            wpos = self.weight_pos
            wneg = self.weight_neg

        xg = x.view(b, m, self.unit_size)
        wposg = wpos.view(m, self.unit_size, -1)
        wnegg = wneg.view(m, self.unit_size, -1)

        pos_group = torch.einsum('bmu,muo->bmo', xg, wposg)
        neg_group = torch.einsum('bmu,muo->bmo', xg, wnegg)
        pos = Floor.apply(pos_group).sum(dim=1)
        neg = Floor.apply(neg_group).sum(dim=1)

        y = (pos - neg) * self.scale + self.bias

        return y
