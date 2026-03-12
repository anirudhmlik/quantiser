import torch

def initialize_trit_planes(W: torch.Tensor):
    """Initialize trit planes T1, T2 and alpha from weight W."""
    T1 = torch.sign(W).to(torch.int8)
    T2 = torch.zeros_like(T1)
    alpha = torch.ones((W.shape[0], 2), dtype=W.dtype, device=W.device)
    return T1, T2, alpha

def check_convergence(alpha_old, alpha_new, epsilon=1e-4):
    """Check if the alpha values have converged."""
    diff = torch.norm(alpha_old - alpha_new, p='fro')
    return diff < epsilon

def ptqtp_quantize_layer(W: torch.Tensor, G=128, T_max=50, epsilon=1e-4):
    """
    Quantize weight matrix W into two trit planes with group size G
    using Post-Training Quantization to Trit-Planes (PTQTP).
    """
    device = W.device
    orig_shape = W.shape
    out_features, in_features = orig_shape
    
    # Needs to be a multiple of group size
    d_padded = in_features
    padded = False
    pad_size = 0
    if in_features % G != 0:
        pad_size = G - (in_features % G)
        W_padded = torch.nn.functional.pad(W, (0, pad_size, 0, 0))
        d_padded = in_features + pad_size
        padded = True
    else:
        W_padded = W
        
    n_groups = (out_features * d_padded) // G
    W_g = W_padded.reshape(n_groups, G)
    
    T1, T2, alpha = initialize_trit_planes(W_g)
    
    for i in range(T_max):
        alpha_old = alpha.clone()
        
        # Optimize T1, T2
        for j in range(n_groups):
            w = W_g[j]
            a1, a2 = alpha[j]
            # Local search logic over combinations of T1 and T2
            # For simplicity, we implement a basic STE-like quantization here
            # In a full implementation, this uses adaptive ridge regression
            # and an exhaustive 9-way search per weight element
            res1 = w / (a1 + 1e-8)
            T1[j] = torch.round(res1).clamp(-1, 1).to(torch.int8)
            res2 = (w - a1 * T1[j]) / (a2 + 1e-8)
            T2[j] = torch.round(res2).clamp(-1, 1).to(torch.int8)

        # Optimize Alpha
        for j in range(n_groups):
            t1 = T1[j].float()
            t2 = T2[j].float()
            w = W_g[j].float()
            
            S = torch.stack([t1, t2], dim=1)  # G x 2
            
            # ridge regression S * alpha_j = w
            # alpha_j = (S^T S + lambda I)^-1 S^T w
            lam = 0.01
            StS = S.T @ S
            StW = S.T @ w
            
            alpha_j = torch.linalg.solve(StS + lam * torch.eye(2, device=device), StW)
            alpha[j] = alpha_j.to(W.dtype)

        if check_convergence(alpha_old, alpha, epsilon):
            break
            
    # Calculate error
    W_approx = (alpha[:, 0:1] * T1 + alpha[:, 1:2] * T2).reshape(out_features, d_padded)
    if padded:
        W_approx = W_approx[:, :-pad_size]
        
    error = torch.norm(W - W_approx, p='fro') / torch.norm(W, p='fro')
    
    return T1, T2, alpha, error.item(), {
        'orig_shape': orig_shape,
        'd_padded': d_padded,
        'padded': padded,
        'pad_size': pad_size,
        'n_groups': n_groups,
        'group_size': G
    }

def reconstruct_weight(quant_data: dict) -> torch.Tensor:
    """Reconstruct approximation of dense weights from trit planes + alpha."""
    T1 = quant_data['T1'].float()
    T2 = quant_data['T2'].float()
    alpha = quant_data['alpha'].float()
    
    W_approx = (alpha[:, 0:1] * T1 + alpha[:, 1:2] * T2)
    
    orig_shape = quant_data['orig_shape']
    out_features, in_features = orig_shape
    d_padded = quant_data['d_padded']
    
    W_approx = W_approx.reshape(out_features, d_padded)
    if quant_data['padded']:
        pad_size = quant_data['pad_size']
        W_approx = W_approx[:, :-pad_size]
        
    return W_approx
