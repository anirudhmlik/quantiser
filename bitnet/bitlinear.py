import torch
import torch.nn as nn
import torch.nn.functional as F

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: pass gradient unchanged
        return grad_output, None

def weight_quant(w, lambda_factor=1.0):
    """
    Ternary weight quantization with Lambda warmup.
    W_q = round(clamp(W * scale, -1, 1))
    """
    scale = 1.0 / (w.abs().mean().clamp(min=1e-5))
    w_scaled = w * scale * lambda_factor
    w_q = RoundSTE.apply(w_scaled.clamp(-1, 1))
    return w_q

def activation_quant(x):
    """
    Activation quantization to 8-bit.
    """
    scale = 127.0 / (x.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5))
    x_scaled = x * scale
    x_q = RoundSTE.apply(x_scaled.clamp(-128, 127))
    return x_q / scale

class BitLinear(nn.Module):
    """
    BitLinear layer as described in the BitNet b1.58 paper.
    Replaces nn.Linear.
    """
    def __init__(self, in_features, out_features, bias=False):
        super(BitLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.norm = nn.LayerNorm(in_features, elementwise_affine=False)
        self.lambda_factor = 1.0 # Will be updated by scheduler
            
    def forward(self, x):
        # 1. Normalize activations
        x_norm = self.norm(x)
        
        # 2. Quantize activations (during training we might want to skip this early on, 
        # but the paper suggests keeping it or keeping it simple. We'll use lambda_factor only on weights)
        x_q = activation_quant(x_norm)
        
        # 3. Quantize weights
        w_q = weight_quant(self.weight, self.lambda_factor)
        
        # 4. Dense linear
        out = F.linear(x_q, w_q, self.bias)
        
        return out
        
    @classmethod
    def from_linear(cls, linear_layer: nn.Linear):
        """Create a BitLinear layer from an existing nn.Linear layer."""
        has_bias = linear_layer.bias is not None
        bit_linear = cls(
            in_features=linear_layer.in_features,
            out_features=linear_layer.out_features,
            bias=has_bias
        )
        
        # Copy weights
        bit_linear.weight.data.copy_(linear_layer.weight.data)
        if has_bias:
            bit_linear.bias.data.copy_(linear_layer.bias.data)
            
        return bit_linear
