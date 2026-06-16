import torch
import torch.nn.functional as F


def _to01(x):
    return (x * 0.5 + 0.5).clamp(0, 1)


def _to_norm(x):
    return (x.clamp(0, 1) - 0.5) / 0.5


def _gaussian_blur(x01, sigma):
    if isinstance(sigma, torch.Tensor):
        s = float(sigma.max())
    else:
        s = float(sigma)
    if s <= 1e-3:
        return x01
    k = max(3, int(2 * round(2 * s) + 1))
    r = k // 2
    xs = torch.arange(k, device=x01.device, dtype=x01.dtype) - r
    g = torch.exp(-(xs ** 2) / (2 * s * s))
    g = (g / g.sum()).view(1, 1, 1, k)
    C = x01.shape[1]
    gh = g.transpose(-1, -2).expand(C, 1, k, 1)
    gw = g.expand(C, 1, 1, k)
    x = F.pad(x01, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, gh, groups=C)
    x = F.conv2d(x, gw, groups=C)
    return x


def augment(x, strength, seed_offset=0):
    B = x.shape[0]
    dev = x.device
    x01 = _to01(x.detach())
    # contrast + brightness + gamma
    contrast = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * (0.6 * strength)
    bright = (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * (0.3 * strength)
    mean = x01.mean(dim=(2, 3), keepdim=True)
    x01 = (x01 - mean) * contrast + mean + bright
    x01 = x01.clamp(1e-4, 1)
    gamma = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * (0.6 * strength)
    x01 = x01.pow(gamma)
    # blur (strong only, with prob)
    if strength > 0.5 and torch.rand(1, device=dev).item() < 0.7:
        x01 = _gaussian_blur(x01, sigma=0.4 + 1.2 * strength)
    # additive Gaussian noise
    x01 = x01 + torch.randn_like(x01) * (0.06 * strength)
    x01 = x01.clamp(0, 1)
    # random erasing (strong only)
    if strength > 0.5:
        H, W = x01.shape[-2:]
        for b in range(B):
            if torch.rand(1, device=dev).item() < 0.4:
                eh = max(1, int(H * (0.15 + 0.25 * torch.rand(1).item())))
                ew = max(1, int(W * (0.05 + 0.10 * torch.rand(1).item())))
                top = int(torch.randint(0, max(1, H - eh), (1,)).item())
                left = int(torch.randint(0, max(1, W - ew), (1,)).item())
                x01[b, :, top:top + eh, left:left + ew] = torch.rand(1, device=dev)
    return _to_norm(x01)
