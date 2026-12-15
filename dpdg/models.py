import math
import torch
from torch import nn
from torch.nn import functional as F
from scn_cp.model import BirdClassifier


def norm(x):
    return F.normalize(x, dim=-1)


def grouped(h):
    v, i = h.reshape(-1, 4, 512).topk(52, dim=2)
    extra = (
        F.one_hot(v[:, :, 51].argmax(1), 4)
        if not h.is_cuda
        else (v[:, :, 51].argmax(1, keepdim=True) == torch.arange(4, device=h.device))
    )
    a = torch.cat((v[:, :, :51], (v[:, :, 51] * extra)[:, :, None]), -1)
    return torch.zeros_like(h).view(-1, 4, 512).scatter(2, i, a).flatten(1)


def groupk(h, k):
    if k == 205 and h.shape[1] == 2048:
        return grouped(h)
    x = h.reshape(len(h), 4, -1)
    q, r = divmod(k, 4)
    # At most r additional winners can come from any one group.
    v, i = x.topk(min(q + r, x.shape[-1]), dim=2)
    if r:
        more = v[:, :, q:].reshape(len(h), -1)
        extra, idx = more.topk(r, dim=1)
        pick = torch.zeros_like(more).scatter(1, idx, extra).reshape(len(h), 4, r)
        v = torch.cat([v[:, :, :q], pick], dim=2)
    return torch.zeros_like(x).scatter(2, i, v).flatten(1)


class Dual(nn.Module):
    def __init__(self, w, k):
        super().__init__()
        self.w = nn.Parameter(torch.empty(4, 128, w // 4).uniform_(-(128**-0.5), 128**-0.5))
        self.b = nn.Parameter(torch.empty(4, w // 4).uniform_(-(128**-0.5), 128**-0.5))
        self.dense = nn.Linear(512, w, bias=False)
        self.k = k

    def forward(self, e):
        x = e[:, 128:]
        h = F.softplus(
            torch.bmm(x.reshape(-1, 4, 128).transpose(0, 1), self.w).transpose(0, 1) + self.b
        ).flatten(1)
        u = norm(h if self.k == h.shape[1] else groupk(h, self.k))
        v = norm(F.softplus(self.dense(x)))
        return norm(0.5 * u + 0.5 * v), u, v, 0.5


class DPDG(BirdClassifier):
    def __init__(self, c, arm, k):
        BirdClassifier.__init__(self, **c["model_args"])
        self.dg_projection = Dual(c["model_args"]["dg_width"], k)
        self.arm = arm

    def encode(self, t):
        return self.dg_projection(self.descriptors(t))[0]

    def both(self, t):
        z, u, v, g = self.dg_projection(self.descriptors(t))
        return self.classify(z), u, v, g, z


def build(arm, classes=200, width=2048, k=None, seed=3101):
    """Match original initialization order including the discarded full projection."""
    assert arm in ("M0", "M1", "M3", "M6") and width % 4 == 0
    k = width if arm in ("M0", "M3") else (round(width * 0.1) if k is None else k)
    if not 1 <= k <= width:
        raise ValueError("k must be in [1,width]")
    torch.manual_seed(seed)
    cfg = dict(
        num_classes=classes,
        feature_dim=768,
        descriptor_dim=128,
        local_queries=4,
        descriptor_source="patch-only",
        dg_width=width,
        active_fraction=k / width,
        dg=arm in ("M1", "M6"),
    )
    m = DPDG(dict(model_args=cfg), arm, k) if arm in ("M3", "M6") else BirdClassifier(**cfg)
    assert sum(x.numel() for x in m.parameters()) == 100224 + (641 + classes) * width
    return m
