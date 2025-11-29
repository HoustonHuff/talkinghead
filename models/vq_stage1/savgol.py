import torch
import torch.nn.functional as F

def savgol_filter_1d(x: torch.Tensor, window_length: int = 7, polyorder: int = 2) -> torch.Tensor:
    """
    Apply 1D Savitzky-Golay filter to a 1D torch tensor.
    
    Args:
        x (Tensor): Input tensor of shape [T]
        window_length (int): Length of the filter window (must be odd)
        polyorder (int): Polynomial order to fit (must be < window_length)

    Returns:
        Tensor: Smoothed output, same shape as x
    """
    if x.ndim != 1:
        raise ValueError("Input must be 1D")
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd")
    if polyorder >= window_length:
        raise ValueError("polyorder must be less than window_length")

    half_window = (window_length - 1) // 2
    device, dtype = x.device, x.dtype

    # Build Vandermonde matrix
    A = torch.stack([
        torch.arange(-half_window, half_window + 1, device=device, dtype=dtype) ** i
        for i in range(polyorder + 1)
    ], dim=1)  # Shape: [W, polyorder+1]

    # Solve least squares
    coeffs = torch.linalg.pinv(A)[0]  # First row gives smoothing filter
    coeffs = coeffs.flip(0).view(1, 1, -1)  # For conv1d

    # Pad and apply as 1D convolution
    x_ = x.view(1, 1, -1)  # [N, C, L]
    x_padded = F.pad(x_, (half_window, half_window), mode='reflect')
    y = F.conv1d(x_padded, coeffs).squeeze()
    return y