"""Optional CUB width-2048 branch and fusion definitions used in preliminary comparisons."""
from .models import *


def sparse(h):
    v, i = h.topk(205, dim=1, sorted=False)
    return torch.zeros_like(h).scatter(1, i, v)


class Branches(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm.split("-")[0]
        self.w = nn.Parameter(torch.empty(4, 128, 512).uniform_(-(128**-0.5), 128**-0.5))
        self.b = nn.Parameter(torch.empty(4, 512).uniform_(-(128**-0.5), 128**-0.5))
        if self.arm != "M2":
            self.dense = nn.Linear(512, 2048, bias=False)
        if self.arm == "F5":
            self.gate = nn.Linear(512, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        elif self.arm in ("F4", "F6"):
            self.gate = nn.Parameter(torch.zeros(1 if self.arm == "F4" else 2048))

    def forward(self, x):
        x = x[:, 128:]
        h = F.softplus(
            torch.bmm(x.reshape(-1, 4, 128).transpose(0, 1), self.w).transpose(0, 1) + self.b
        ).flatten(1)
        a = self.arm
        u = norm(h if a == "M3" else sparse(h) if a == "M4" else grouped(h))
        if a == "M2":
            return u, u, None, 1.0
        r = F.softplus(self.dense(x))
        v = norm(sparse(r) if a == "M5" else r)
        if a == "F5":
            g = self.gate(x).sigmoid()
        elif a in ("F4", "F6"):
            g = self.gate.sigmoid()
        else:
            g = {"F1": 0.25, "F3": 0.75}.get(a, 0.5)
        return norm(g * u + (1 - g) * v), u, v, g


class PM(BirdClassifier):
    def __init__(self, c, arm):
        super().__init__(**c["model_args"])
        self.dg_projection = Branches(arm)
        self.arm = arm

    def encode(self, t):
        return self.dg_projection(self.descriptors(t))[0]

    def both(self, t):
        z, u, v, g = self.dg_projection(self.descriptors(t))
        return self.classify(z), u, v, g, z


def dynamic(a, b):
    pa, pb = a.softmax(1), b.softmax(1)

    def margin(t):
        h = t.topk(2, dim=1).values
        return h[:, 0] - h[:, 1]

    def inv(p):
        return 1 / (-(p * p.clamp_min(1e-20).log()).sum(1)).clamp_min(1e-12)

    for l, r in [(margin(a), margin(b)), (pa.amax(1), pb.amax(1)), (inv(pa), inv(pb))]:
        w = torch.where(l + r > 0, l / (l + r), 0.5)[:, None]
        yield w * a + (1 - w) * b, w
