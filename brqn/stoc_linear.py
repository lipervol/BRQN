from .utils import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math
from collections import defaultdict


# Linear layer with stochastic weights
class StocLinear(nn.Module):
    def __init__(self, in_features, out_features, mean, std, partition_limits=(16, 8), merge_rate=(2.0, 1.0), regen_partitions_thresholds=(0.01, 0.01), input_quan_nbit=4, weight_quan_nbit=1, partitions_drop_rate=0.1, DFA_rank=32, chunk_K=4096):
        super().__init__()
        # Attribute Definition
        self.in_features, self.out_features = in_features, out_features
        self.mean = mean # RRAM cell conductance mean
        self.std = std # RRAM cell conductance std
        self.H_limit = partition_limits[0] # Partition size limited by circuit design
        self.W_limit = max(int(partition_limits[1] * merge_rate[1]), 1) # Partition size limited by circuit design
        self.input_quan_nbit = input_quan_nbit
        self.weight_quan_nbit = weight_quan_nbit
        self.weights_para_pos = nn.Parameter(torch.normal(0, 1, (in_features, out_features*weight_quan_nbit)))
        self.weights_para_neg = nn.Parameter(torch.normal(0, 1, (in_features, out_features*weight_quan_nbit)))
        self.weights_map_pos = None
        self.weights_map_neg = None
        self.payload_pos = nn.Parameter(self._initial_payload(self.in_features, self.out_features * self.weight_quan_nbit))
        self.payload_neg = nn.Parameter(self._initial_payload(self.in_features, self.out_features * self.weight_quan_nbit))
        self._cached_payload_pos = None
        self._cached_payload_neg = None
        self._regen_partitions_threshold_pos = regen_partitions_thresholds[0]
        self._regen_partitions_threshold_neg = regen_partitions_thresholds[1]
        self.partitions_drop_rate = partitions_drop_rate
        self.partitions_pos = None
        self.partitions_neg = None
        self.mask_H = int(self.H_limit * merge_rate[0])
        self.masks_pos_info = None
        self.masks_neg_info = None
        self.weights_pos = None
        self.weights_neg = None
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        # DFA settings
        self.init_DFA_rank = DFA_rank
        payload_numel = self.in_features * self.out_features * self.weight_quan_nbit
        self.register_buffer('DFA_rank', torch.tensor(DFA_rank, dtype=torch.long))
        self.register_buffer('P_pos', torch.randn(self.DFA_rank, self.out_features) / (self.DFA_rank ** 0.5))
        self.register_buffer('B_pos', torch.randn(payload_numel, self.DFA_rank) / (self.DFA_rank ** 0.5))
        self.register_buffer('P_neg', torch.randn(self.DFA_rank, self.out_features) / (self.DFA_rank ** 0.5))
        self.register_buffer('B_neg', torch.randn(payload_numel, self.DFA_rank) / (self.DFA_rank ** 0.5))
        self.register_full_backward_hook(self._dfa_hook)
        # OOM mitigation settings
        self.chunk_K = chunk_K
        # Frozen state flags
        self.frozen_all = False
        self.frozen_payload = False
        self.frozen_weights_para = False
        
    # Payload initialization with random ellipses, rectangles and spikes to create a complex distribution for partitioning
    @staticmethod
    def _initial_payload(H, W):
        payload = torch.zeros(H, W, dtype=torch.float32)
        num_ellipses = 30
        for _ in range(num_ellipses):
            cx = random.uniform(0, W)
            cy = random.uniform(0, H) 
            a = random.uniform(5, 20)
            b = random.uniform(5, 20)
            angle = random.uniform(0, math.pi)
            intensity = random.uniform(5, 20)

            y = torch.arange(H, dtype=torch.float32).view(-1, 1).expand(H, W)
            x = torch.arange(W, dtype=torch.float32).view(1, -1).expand(H, W)

            x_rot = (x - cx) * math.cos(angle) + (y - cy) * math.sin(angle)
            y_rot = -(x - cx) * math.sin(angle) + (y - cy) * math.cos(angle)

            dist2 = (x_rot / a)**2 + (y_rot / b)**2
            mask = dist2 <= 1.0

            payload[mask] += intensity * (1.0 - dist2[mask].sqrt())
        num_rects = 20
        for _ in range(num_rects):
            r0 = random.randint(0, H-1)
            r1 = random.randint(r0, min(H-1, r0+random.randint(5, 25)))
            c0 = random.randint(0, W-1)
            c1 = random.randint(c0, min(W-1, c0+random.randint(5, 25)))
            intensity = random.uniform(10, 30)
            payload[r0:r1+1, c0:c1+1] += intensity
        num_spikes = 50
        for _ in range(num_spikes):
            r = random.randint(0, H-1)
            c = random.randint(0, W-1)
            payload[r, c] += random.uniform(50, 100)
        noise = torch.rand(H, W) * 2.0
        payload += noise
        payload = torch.clamp(payload, min=0.0)
        payload = payload / payload.max()

        return payload

    # Partitioning algorithm using a recursive binary splitting strategy based on the cumulative sums of the payload to find balanced splits, implemented with torch.jit.script for efficiency
    @staticmethod
    def _get_partitions(payload: torch.Tensor, H_limit: int, W_limit: int):
        H, W = payload.shape
        device = payload.device

        pref = torch.zeros((H + 1, W + 1), dtype=torch.float32, device=device)
        pref[1:, 1:] = torch.cumsum(torch.cumsum(payload, dim=0), dim=1)

        stack = [(0, H, 0, W)]
        leaves = []

        while stack:
            r1, r2, c1, c2 = stack.pop()
            height = r2 - r1
            width = c2 - c1

            if height <= H_limit and width <= W_limit:
                leaves.append((r1, r2, c1, c2))
                continue

            if height * W_limit >= width * H_limit:
                row_sums = (pref[r1+1:r2+1, c2] - pref[r1:r2, c2] -
                            pref[r1+1:r2+1, c1] + pref[r1:r2, c1])
                cum = torch.cumsum(row_sums, dim=0)
                total = cum[-1].item()
                if total == 0:
                    best_r = (r1 + r2) // 2
                else:
                    target = total / 2.0
                    best_idx = torch.argmin(torch.abs(cum[:-1] - target)).item()
                    best_r = r1 + best_idx + 1
                if best_r <= r1 or best_r >= r2:
                    best_r = (r1 + r2) // 2

                if best_r > r1:
                    stack.append((r1, best_r, c1, c2))
                if best_r < r2:
                    stack.append((best_r, r2, c1, c2))
            else:
                col_sums = (pref[r2, c1+1:c2+1] - pref[r1, c1+1:c2+1] -
                            pref[r2, c1:c2] + pref[r1, c1:c2])
                cum = torch.cumsum(col_sums, dim=0)
                total = cum[-1].item()
                if total == 0:
                    best_c = (c1 + c2) // 2
                else:
                    target = total / 2.0
                    best_idx = torch.argmin(torch.abs(cum[:-1] - target)).item()
                    best_c = c1 + best_idx + 1
                if best_c <= c1 or best_c >= c2:
                    best_c = (c1 + c2) // 2

                if best_c > c1:
                    stack.append((r1, r2, c1, best_c))
                if best_c < c2:
                    stack.append((r1, r2, best_c, c2))

        return leaves

    # Regenerate partitions if payload changes significantly during training, with a threshold to avoid excessive computation
    def _gen_partitions(self):
        def regen_partitions(payload, cached_payload, partitions, threshold):
            if partitions == None:
                return True
            if not self.training or not payload.requires_grad:
                 return False
            change_rate = (payload - cached_payload).abs().mean() / (cached_payload.abs().mean() + 1e-8)
            return change_rate > threshold

        def get_masks(partitions, H):
            n = len(partitions)
            W = self.out_features * self.weight_quan_nbit

            adj = [[] for _ in range(n)]

            left_map = defaultdict(list)
            right_map = defaultdict(list)

            top_map = defaultdict(list)
            bottom_map = defaultdict(list)

            for i,(r1,r2,c1,c2) in enumerate(partitions):
                left_map[c1].append(i)
                right_map[c2].append(i)
                top_map[r1].append(i)
                bottom_map[r2].append(i)

            for c in right_map:
                if c not in left_map:
                    continue

                A = right_map[c]
                B = left_map[c]

                for i in A:
                    r1,r2,_,_ = partitions[i]

                    for j in B:
                        rr1,rr2,_,_ = partitions[j]

                        if min(r2,rr2) > max(r1,rr1):
                            adj[i].append(j)
                            adj[j].append(i)

            for r in bottom_map:
                if r not in top_map:
                    continue

                A = bottom_map[r]
                B = top_map[r]

                for i in A:
                    _,_,c1,c2 = partitions[i]

                    for j in B:
                        _,_,cc1,cc2 = partitions[j]

                        if min(c2,cc2) > max(c1,cc1):
                            adj[i].append(j)
                            adj[j].append(i)

            unused = set(range(n))
            groups = []

            while unused:
                seed = max(
                    unused,
                    key=lambda i:
                    (partitions[i][1]-partitions[i][0]) *
                    (partitions[i][3]-partitions[i][2])
                )
                group = []
                q = [seed]
                unused.remove(seed)
                min_r = partitions[seed][0]
                max_r = partitions[seed][1]

                while q:
                    cur = q.pop()
                    group.append(cur)
                    candidates = []

                    for nb in adj[cur]:
                        if nb not in unused:
                            continue

                        r1,r2,_,_ = partitions[nb]
                        new_min = min(min_r,r1)
                        new_max = max(max_r,r2)
                        span = new_max - new_min

                        if span <= H:

                            candidates.append(
                                (span-(max_r-min_r), nb)
                            )
                    candidates.sort()

                    for _,nb in candidates:
                        if nb not in unused:
                            continue

                        r1,r2,_,_ = partitions[nb]
                        new_min = min(min_r,r1)
                        new_max = max(max_r,r2)

                        if new_max-new_min > H:
                            continue

                        min_r = new_min
                        max_r = new_max
                        unused.remove(nb)
                        q.append(nb)
                groups.append(group)

            K = len(groups)
            masks = torch.zeros(K, H, W, dtype=torch.bool)
            r_index = torch.zeros(K,dtype=torch.long)

            for k,group in enumerate(groups):
                base_r = min(partitions[i][0] for i in group)
                r_index[k] = base_r

                for idx in group:
                    r1,r2,c1,c2 = partitions[idx]
                    rs = r1-base_r
                    re = rs+(r2-r1)
                    masks[k, rs:re, c1:c2] = True

            return (masks, r_index)

        if regen_partitions(self.payload_pos, self._cached_payload_pos, self.partitions_pos, self._regen_partitions_threshold_pos):
            self.partitions_pos = self._get_partitions(self.payload_pos, self.H_limit, self.W_limit)
            self._cached_payload_pos = self.payload_pos.detach().clone()
            self.masks_pos_info = get_masks(self.partitions_pos, self.mask_H)
            
        if regen_partitions(self.payload_neg, self._cached_payload_neg, self.partitions_neg, self._regen_partitions_threshold_neg):
            self.partitions_neg = self._get_partitions(self.payload_neg, self.H_limit, self.W_limit)
            self._cached_payload_neg = self.payload_neg.detach().clone()
            self.masks_neg_info = get_masks(self.partitions_neg, self.mask_H)

    # Regenerate weights by sampling noise and applying the binary masks to create the final stochastic weights for the forward pass
    def _gen_weights(self):
        regen_map = self.training or (self.weights_map_pos is None) or (self.weights_map_neg is None)
        if regen_map:
            self.weights_map_pos = Binary.apply(self.weights_para_pos)
            self.weights_map_neg = Binary.apply(-1 * self.weights_para_neg)

        pos_noise = torch.normal(self.mean, self.std, self.weights_map_pos.shape, device=self.weights_map_pos.device)
        neg_noise = torch.normal(self.mean, self.std, self.weights_map_neg.shape, device=self.weights_map_neg.device)
        self.weights_pos = self.weights_map_pos * torch.clip(pos_noise, min=0)
        self.weights_neg = self.weights_map_neg * torch.clip(neg_noise, min=0)

    # DFA hook to compute gradients for the payload parameters
    def _dfa_hook(self, module, grad_input, grad_output):
        if self.frozen_payload or self.frozen_all:
            return

        delta = grad_output[0].detach()
        delta_mean = delta.mean(dim=0)

        delta_proj_pos = delta_mean @ self.P_pos.t()
        grad_pos_flat = self.B_pos @ delta_proj_pos
        self.payload_pos.grad = grad_pos_flat.view_as(self.payload_pos)
        
        delta_proj_neg = delta_mean @ self.P_neg.t()
        grad_neg_flat = self.B_neg @ delta_proj_neg
        self.payload_neg.grad = grad_neg_flat.view_as(self.payload_neg)
    
    # Set requires_grad for parameters based on frozen state flags to control which parts of the model are trainable during different training phases
    def _set_grad_enabled(self):
        weights_para_grad_enabled = not self.frozen_weights_para and not self.frozen_all
        payload_grad_enabled = not self.frozen_payload and not self.frozen_all
        
        self.weights_para_pos.requires_grad = weights_para_grad_enabled
        self.weights_para_neg.requires_grad = weights_para_grad_enabled
        self.payload_pos.requires_grad = payload_grad_enabled
        self.payload_neg.requires_grad = payload_grad_enabled
        # self.scale.requires_grad = weights_para_grad_enabled
        # self.bias.requires_grad = weights_para_grad_enabled

    @staticmethod
    def cim_accumulate(x, weight, masks, row_ids, chunk_K):
        B = x.shape[0]
        K = masks.shape[0]
        H = masks.shape[1]
        W = masks.shape[2]

        acc = torch.zeros(B, W, device=x.device, dtype=x.dtype)

        for s in range(0, K, chunk_K):
            e = min(s + chunk_K, K)
            row_ids_chunk = row_ids[s:e].clamp(0, weight.shape[0]-1)
            x_chunk = x[:, row_ids_chunk]
            row_flat = row_ids_chunk.reshape(-1)
            w_chunk = weight[row_flat]
            w_chunk = w_chunk.view(e-s, H, W)
            mask_chunk = masks[s:e].to(device=x.device, dtype=torch.bool)

            w_chunk = w_chunk.masked_fill(~mask_chunk, 0)

            group = torch.einsum("bkh,khw->bkw", x_chunk, w_chunk)
            group = Floor.apply(group)
            acc += group.sum(dim=1)

        return acc


    def forward(self, x, regen_weights=True):
        self._set_grad_enabled()
        
        x = Quantize.apply(x, self.input_quan_nbit)
        if x.ndim != 2:
            x = x.view(x.shape[0], -1)
        
        if regen_weights:
            self._gen_partitions()
            self._gen_weights()
        
        drop_index = int(len(self.masks_pos_info[1]) * self.partitions_drop_rate)
        masks_pos = self.masks_pos_info[0][:-drop_index if drop_index != 0 else None].contiguous()
        r_index_pos= self.masks_pos_info[1][:-drop_index if drop_index != 0 else None].long()
        row_ids_pos = (r_index_pos[:, None] + torch.arange(self.mask_H, device=r_index_pos.device)[None, :])
        pos_acc = self.cim_accumulate(
            x=x,
            weight=self.weights_pos,
            masks=masks_pos,
            row_ids=row_ids_pos,
            chunk_K=self.chunk_K
        )

        drop_index = int(len(self.masks_neg_info[1]) * self.partitions_drop_rate)
        masks_neg = self.masks_neg_info[0][:-drop_index if drop_index != 0 else None].contiguous()
        r_index_neg = self.masks_neg_info[1][:-drop_index if drop_index != 0 else None].long()
        row_ids_neg = (r_index_neg[:, None] + torch.arange(self.mask_H, device=r_index_neg.device)[None, :])
        neg_acc = self.cim_accumulate(
            x=x,
            weight=self.weights_neg,
            masks=masks_neg,
            row_ids=row_ids_neg,
            chunk_K=self.chunk_K
        )

        # y
        B = x.shape[0]
        y = torch.zeros((B, self.out_features), device=x.device, dtype=x.dtype)
        for i in range(self.weight_quan_nbit):
            y += (pos_acc[:, i::self.weight_quan_nbit] - neg_acc[:, i::self.weight_quan_nbit]) * (2 ** i)
        y = y * self.scale + self.bias
        
        return y

    # rebuild DFA components if loading a checkpoint with a different DFA rank, to ensure compatibility and allow for flexible model configurations when resuming training or fine-tuning from existing checkpoints
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        rank_key = prefix + "DFA_rank"
        rebuild_dfa = False

        if rank_key in state_dict:
            saved_rank = int(state_dict[rank_key])

            if saved_rank != self.init_DFA_rank:
                rebuild_dfa = True
                print(f"[!]{prefix} DFA rank mismatch: {saved_rank} -> {self.init_DFA_rank}")
                for k in ["DFA_rank","P_pos","P_neg","B_pos","B_neg"]:
                    state_dict.pop(prefix + k, None)

        super()._load_from_state_dict(state_dict, prefix, local_metadata,strict=False, missing_keys=missing_keys, unexpected_keys=unexpected_keys, error_msgs=error_msgs)
        if rebuild_dfa:
            self._reset_dfa_rank(self.init_DFA_rank)
    
    def _reset_dfa_rank(self, rank):
        self.DFA_rank.fill_(torch.tensor(rank, dtype=torch.long))
        payload_numel = self.in_features * self.out_features * self.weight_quan_nbit
        self.P_pos = torch.randn(rank, self.out_features) / (rank ** 0.5)
        self.B_pos = torch.randn(payload_numel, rank) / (rank ** 0.5)
        self.P_neg = torch.randn(rank, self.out_features) / (rank ** 0.5)
        self.B_neg = torch.randn(payload_numel, rank) / (rank ** 0.5)
