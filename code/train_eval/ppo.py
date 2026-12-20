"""NN08 Obstacle-Gated Residual PPO."""
import hashlib
import math
import os
from pathlib import Path
import onnx
import torch
from torch import nn
from torch.distributions import Normal
from graph_actor import Actor
from residual_actor import ResidualActorV3

D = 'cuda:0'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reference():
    path = os.environ['ONNX']
    assert sha(path) == '9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c'
    return Actor(onnx.load(path)).to(D).eval().requires_grad_(False)

class Agent(nn.Module):
    def __init__(self, arm, ref):
        super().__init__()
        assert arm == 'R'
        self.arm = arm
        torch.manual_seed(68001)
        self.actor = ResidualActorV3(ref).to(D)
        for p in self.actor.base.parameters():
            assert not p.requires_grad
        assert not self.actor.res[-1].weight.count_nonzero()
        assert not self.actor.res[-1].bias.count_nonzero()
        torch.manual_seed(61001)
        self.value = nn.Sequential(
            nn.Linear(172, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1),
        ).to(D)
        self.logstd = nn.Parameter(torch.full((23,), math.log(0.14), device=D))

    def forward(self, x):
        return self.actor(x)

    def dist(self, x):
        return Normal(self(x), self.logstd.clamp(-3.0, -1.3).exp(), validate_args=False)

    def groups(self):
        return [
            dict(params=self.actor.res.parameters(), lr=1.5e-4),
            dict(params=[self.logstd], lr=1e-4),
            dict(params=self.value.parameters(), lr=3e-4),
        ]

def gae(r, value, end, last):
    adv = torch.zeros_like(r)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        cont = (~end[t]).float()
        acc = r[t] - value[t] + 0.99 * cont * (last + 0.95 * acc)
        adv[t] = acc
        last = value[t]
    return adv, adv + value

@torch.no_grad()
def collect(w, state, agent, horizon, gen):
    rows = []
    terms = None
    for _ in range(horizon):
        x, c = state
        dist = agent.dist(x)
        a = dist.mean + dist.stddev * torch.randn(dist.mean.shape, device=D, generator=gen)
        lp = dist.log_prob(a).sum(1)
        val = agent.value(c).flatten()
        state, r, done, term = w.step(a, True)
        near = w.last_near.float()
        rows.append((x, c, a, lp, val, r, done, dist.mean, dist.stddev, near))
        terms = term if terms is None else terms + term
    x, c, a, lp, v, r, done, mu, sd, near = [torch.stack(col) for col in zip(*rows)]
    adv, ret = gae(r, v, done, agent.value(state[1]).flatten())
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    batch = tuple(t.flatten(0, 1) for t in (x, c, a, lp, adv, ret, mu, sd, near))
    return state, batch, terms / horizon

def objective(net, ref, batch):
    x, c, a, lp, adv, ret, mu, sd, near = batch
    dist = net.dist(x)
    logratio = dist.log_prob(a).sum(1) - lp
    ratio = logratio.exp()
    pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
    value = (net.value(c).flatten() - ret).square().mean()
    entropy = dist.entropy().sum(1).mean()
    delta = dist.mean - ref(x[:, :80])
    sq = delta.square().mean(1)
    far_w = 1.0 - near
    mse_far = (sq * far_w).sum() / far_w.sum().clamp_min(1.0)
    mse_near = (sq * near).sum() / near.sum().clamp_min(1.0)
    kl = torch.distributions.kl_divergence(Normal(mu, sd, validate_args=False), dist).sum(1).mean()
    loss = pi + 0.5 * value - 0.001 * entropy + 0.02 * mse_far
    return loss, torch.stack([
        pi, value, entropy, kl, mse_far.sqrt(), mse_near.sqrt(), (abs(ratio - 1) > 0.2).float().mean()
    ]).detach()

FIELDS = ['actor_loss', 'critic_mse', 'entropy', 'kl', 'ref_rmse_far', 'ref_rmse_near', 'clip_fraction']

def update(net, ref, batch, opt=None, gen=None):
    dry = opt is None
    logs = []
    early = False
    for _ in range(1 if dry else 3):
        ids = torch.randperm(len(batch[0]), generator=gen, device=D)
        for idx in ids.split(4096):
            loss, m = objective(net, ref, [t[idx] for t in batch])
            if not torch.isfinite(loss) or not torch.isfinite(m).all() or m[3] >= 0.12:
                raise RuntimeError(f'nonfinite or excessive KL: {m[3].item():.4f}')
            if m[3] >= 0.025:
                early = True
                break
            net.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            if not dry:
                opt.step()
            logs.append(m)
        if early:
            break
    assert logs
    return dict(zip(FIELDS, torch.stack(logs).mean(0).tolist()), early_stop=early,
                optimizer_steps=0 if dry else len(logs))
