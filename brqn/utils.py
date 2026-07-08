import torch


# Binarization function with STE
class Binary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        return (tensor > 0).to(dtype=tensor.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone()

# Analog ADC sampling and quantization process with STE
class Floor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        tensor = torch.floor(tensor)
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone()

# Input quantization function with STE
class Quantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, nbit):
        qmax = 2 ** nbit - 1
        reduce_dims = tuple(range(1, input.ndim)) if input.ndim > 1 else (0,)
        min_val = input.amin(dim=reduce_dims, keepdim=True)
        max_val = input.amax(dim=reduce_dims, keepdim=True)
        denom = (max_val - min_val).clamp_min(1e-8)
        input_norm = (input - min_val) / denom
        input_q = torch.round(input_norm * qmax) / qmax
        return min_val + input_q * denom
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None
    