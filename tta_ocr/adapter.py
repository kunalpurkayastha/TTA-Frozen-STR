import torch
import torch.nn as nn


class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, r: int = 64, act=nn.GELU):
        super().__init__()
        self.dim = dim
        self.r = r
        self.down = nn.Linear(dim, r)
        self.act = act()
        self.up = nn.Linear(r, dim)
        nn.init.zeros_(self.up.weight)   # identity init: a(x) = x at start
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))


def _find_classifier(model, n_classes=None):
    linears = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError("no Linear classifier found in model")
    if n_classes is not None:
        for n, m in reversed(linears):
            if m.out_features == n_classes:
                return n, m
    return linears[-1]


def attach_adapter(model, r=64, n_classes=None, adapter=None):
    name, clf = _find_classifier(model, n_classes)
    dim = clf.in_features
    device = next(model.parameters()).device
    if adapter is None:
        adapter = BottleneckAdapter(dim, r).to(device)
    elif adapter.dim != dim:
        raise ValueError(f"adapter dim {adapter.dim} != classifier in_features {dim}")

    def pre_hook(module, args, kwargs):
        if not args:
            return None
        x = adapter(args[0])
        return (x,) + tuple(args[1:]), kwargs

    handle = clf.register_forward_pre_hook(pre_hook, with_kwargs=True)
    info = {"classifier": name, "feature_dim": dim, "rank": r,
            "n_adapter_params": int(sum(p.numel() for p in adapter.parameters()))}
    return adapter, handle, info


def freeze_backbone_train_adapter(model, adapter):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in adapter.parameters():
        p.requires_grad_(True)
    return list(adapter.parameters())


def save_adapter(adapter, path, meta=None):
    torch.save({"state_dict": adapter.state_dict(), "dim": adapter.dim,
                "r": adapter.r, "meta": meta or {}}, path)


def load_adapter(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    a = BottleneckAdapter(ckpt["dim"], ckpt["r"]).to(device)
    a.load_state_dict(ckpt["state_dict"])
    return a, ckpt.get("meta", {})
