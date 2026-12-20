"""Frozen k1_stairs.onnx base + zero-initialized output-level terrain residual MLP."""
import copy
import torch
from torch import nn

class ResidualActorV3(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.base = copy.deepcopy(original).eval().requires_grad_(False)
        self.res = nn.Sequential(
            nn.Linear(157, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 23),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def delta(self, x):
        t=x[:,80:]
        inp=torch.cat([x[:,:80],(t*5.0).clamp(-3.,3.)],dim=1)
        raw_delta=2.2*torch.tanh(self.res(inp))
        gate=((t.abs().amax(dim=1,keepdim=True)-.02)/.04).clamp(0.,1.)
        return gate*raw_delta

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 157:
            raise ValueError('Expected [batch,157]')
        with torch.no_grad():
            base_out = self.base(x[:, :80])
        return base_out + self.delta(x)
