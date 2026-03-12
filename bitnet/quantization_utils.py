import torch

def activation_quant(x: torch.Tensor) -> torch.Tensor:
    """
    Quantize activations to 8-bit ([-128, 127]).
    Uses per-token absolute maximum scaling.
    """
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5)
    return (x * scale).round().clamp(-128, 127)

def pack_ternary(T: torch.Tensor) -> tuple[torch.Tensor, int]:
    """
    Pack ternary values {-1, 0, 1} into 2-bit representation.
    Returns the packed tensor and the number of padded elements.
    """
    device = T.device
    # Map {-1, 0, 1} -> {2, 0, 1}
    T_mapped = torch.where(T == -1, torch.tensor(2, dtype=torch.int8, device=device), T.to(torch.int8))
    
    T_flat = T_mapped.flatten()
    N = T_flat.numel()
    
    pad_size = (4 - (N % 4)) % 4
    if pad_size > 0:
        T_flat = torch.cat([T_flat, torch.zeros(pad_size, dtype=torch.int8, device=device)])
        
    packed = (T_flat[0::4] & 0x3) | \
             ((T_flat[1::4] & 0x3) << 2) | \
             ((T_flat[2::4] & 0x3) << 4) | \
             ((T_flat[3::4] & 0x3) << 6)
             
    return packed.to(torch.uint8), pad_size

def unpack_ternary(packed: torch.Tensor, original_size: int, pad_size: int) -> torch.Tensor:
    """Unpack 2-bit representation back to ternary {-1, 0, 1}."""
    device = packed.device
    T0 = packed & 0x3
    T1 = (packed >> 2) & 0x3
    T2 = (packed >> 4) & 0x3
    T3 = (packed >> 6) & 0x3
    
    T_flat = torch.stack([T0, T1, T2, T3], dim=1).flatten()
    if pad_size > 0:
        T_flat = T_flat[:-pad_size]
        
    # Map {2, 0, 1} -> {-1, 0, 1}
    T_unpacked = torch.where(T_flat == 2, torch.tensor(-1, dtype=torch.int8, device=device), T_flat.to(torch.int8))
    
    return T_unpacked

def compute_model_size_fp16(model: torch.nn.Module) -> int:
    """Compute the size of the model in bytes assuming FP16."""
    size = 0
    for param in model.parameters():
        size += param.numel() * 2
    return size
