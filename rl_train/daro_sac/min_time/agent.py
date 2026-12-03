"""Constrained SAC (SAC-Lagrangian) with one cost critic per constraint.

  Reward critic : twin Q_r (clipped double Q), Bellman target r + g (min Q_r' - alpha log pi')
  Cost critics  : twin Q_c with K outputs (one per constraint); pessimistic max over the
                  twins, target c + g_c Q_c'(s', a')
  Actor         : min_phi  E[ alpha log pi - Q_r + sum_k lambda_k Q_c,k ] / (1 + sum_k lambda_k)
  Temperature   : auto-tuned to the target entropy -dim(A)
  Multipliers   : projected dual ascent on episode-level constraint statistics,
                  lambda_k <- max(0, lambda_k + eta (J_k - limit_k) / limit_scale_k)
"""

from __future__ import annotations

import copy
import json
import os
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN, LOG_STD_MAX, EPS = -5.0, 2.0, 1e-6


def mlp(sizes, act=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class TwinQ(nn.Module):
    def __init__(self, s_dim, a_dim, hidden, n_out=1):
        super().__init__()
        self.q1 = mlp([s_dim + a_dim, *hidden, n_out])
        self.q2 = mlp([s_dim + a_dim, *hidden, n_out])

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x), self.q2(x)


class Actor(nn.Module):
    """tanh-squashed Gaussian on [-1, 1]^A (the env maps it to v and the DVFS level)."""

    def __init__(self, s_dim, a_dim, hidden):
        super().__init__()
        self.trunk = mlp([s_dim, *hidden])
        self.trunk.append(nn.ReLU())
        self.mu = nn.Linear(hidden[-1], a_dim)
        self.log_std = nn.Linear(hidden[-1], a_dim)

    def forward(self, s):
        h = self.trunk(s)
        mu = self.mu(h)
        std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        dist = Normal(mu, std)
        x = dist.rsample()
        a = torch.tanh(x)
        logp = (dist.log_prob(x) - torch.log(1 - a.pow(2) + EPS)).sum(-1, keepdim=True)
        return a, logp, torch.tanh(mu)


class Replay:
    def __init__(self, s_dim, a_dim, k, cap):
        self.cap, self.n, self.i = int(cap), 0, 0
        self.s = np.zeros((self.cap, s_dim), np.float32)
        self.a = np.zeros((self.cap, a_dim), np.float32)
        self.r = np.zeros((self.cap, 1), np.float32)
        self.c = np.zeros((self.cap, k), np.float32)
        self.s2 = np.zeros((self.cap, s_dim), np.float32)
        self.d = np.zeros((self.cap, 1), np.float32)

    def add(self, s, a, r, c, s2, d):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.c[i], self.s2[i], self.d[i] = s, a, r, c, s2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng, dev):
        idx = rng.integers(0, self.n, size=b)
        f = lambda x: torch.as_tensor(x[idx], device=dev)
        return f(self.s), f(self.a), f(self.r), f(self.c), f(self.s2), f(self.d)


class ConstrainedSAC:
    def __init__(self, s_dim: int, a_dim: int, n_costs: int, limits: Sequence[float],
                 hidden=(256, 256), lr=3e-4, gamma=0.999, gamma_cost=0.999, tau=0.005,
                 batch=256, buffer=1_000_000, alpha0=0.1, lam_lr=0.005, lam_max=20.0,
                 lam_init=0.0, cost_names: Sequence[str] = (), seed=0, device='cpu',
                 grad_clip=10.0):
        self.dev = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.s_dim, self.a_dim, self.k = s_dim, a_dim, n_costs
        self.gamma, self.gamma_c, self.tau, self.batch = gamma, gamma_cost, tau, batch
        self.grad_clip = grad_clip
        self.actor = Actor(s_dim, a_dim, hidden).to(self.dev)
        self.qr = TwinQ(s_dim, a_dim, hidden).to(self.dev)
        self.qc = TwinQ(s_dim, a_dim, hidden, n_costs).to(self.dev)
        self.qr_t, self.qc_t = copy.deepcopy(self.qr), copy.deepcopy(self.qc)
        for p in list(self.qr_t.parameters()) + list(self.qc_t.parameters()):
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(alpha0), device=self.dev, requires_grad=True)
        self.target_entropy = -float(a_dim)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_qr = torch.optim.Adam(self.qr.parameters(), lr=lr)
        self.opt_qc = torch.optim.Adam(self.qc.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.lam = np.full(n_costs, float(lam_init))
        self.lam_lr, self.lam_max = lam_lr, lam_max
        self.limits = np.asarray(limits, dtype=float)
        self.cost_names = list(cost_names) or [f'c{i}' for i in range(n_costs)]
        self.buf = Replay(s_dim, a_dim, n_costs, buffer)
        self.hparams = dict(hidden=list(hidden), lr=lr, gamma=gamma, gamma_cost=gamma_cost, tau=tau,
                            batch=batch, alpha0=alpha0, lam_lr=lam_lr, lam_max=lam_max)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.detach().exp())

    @torch.no_grad()
    def act(self, s: np.ndarray, deterministic: bool = False) -> np.ndarray:
        st = torch.as_tensor(np.asarray(s, np.float32), device=self.dev).unsqueeze(0)
        a, _, mu = self.actor(st)
        return (mu if deterministic else a)[0].cpu().numpy()

    def _clip(self, params):
        if self.grad_clip:
            nn.utils.clip_grad_norm_(params, self.grad_clip)

    def update(self) -> dict:
        s, a, r, c, s2, d = self.buf.sample(self.batch, self.rng, self.dev)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2, _ = self.actor(s2)
            q1t, q2t = self.qr_t(s2, a2)
            y_r = r + self.gamma * (1 - d) * (torch.min(q1t, q2t) - alpha * logp2)
            c1t, c2t = self.qc_t(s2, a2)
            y_c = c + self.gamma_c * (1 - d) * torch.max(c1t, c2t)
        q1, q2 = self.qr(s, a)
        loss_qr = F.mse_loss(q1, y_r) + F.mse_loss(q2, y_r)
        self.opt_qr.zero_grad(); loss_qr.backward(); self._clip(self.qr.parameters()); self.opt_qr.step()
        c1, c2 = self.qc(s, a)
        loss_qc = F.mse_loss(c1, y_c) + F.mse_loss(c2, y_c)
        self.opt_qc.zero_grad(); loss_qc.backward(); self._clip(self.qc.parameters()); self.opt_qc.step()

        an, logp, _ = self.actor(s)
        q1n, q2n = self.qr(s, an)
        c1n, c2n = self.qc(s, an)
        lam = torch.as_tensor(self.lam, dtype=torch.float32, device=self.dev)
        qc_pen = (torch.max(c1n, c2n) * lam).sum(-1, keepdim=True)
        loss_a = ((alpha * logp - torch.min(q1n, q2n) + qc_pen) / (1.0 + lam.sum())).mean()
        self.opt_a.zero_grad(); loss_a.backward(); self._clip(self.actor.parameters()); self.opt_a.step()

        loss_alpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(); loss_alpha.backward(); self.opt_alpha.step()

        with torch.no_grad():
            for net, tgt in ((self.qr, self.qr_t), (self.qc, self.qc_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        return dict(loss_qr=loss_qr.item(), loss_qc=loss_qc.item(), loss_a=loss_a.item(),
                    alpha=self.alpha, entropy=-logp.mean().item())

    def update_lambda(self, J: np.ndarray):
        """Projected dual ascent; the step is normalised by max(limit, 0.05) so that the
        small step-rate limits do not make the multipliers jump."""
        g = (np.asarray(J) - self.limits) / np.maximum(self.limits, 0.05)
        self.lam = np.clip(self.lam + self.lam_lr * g, 0.0, self.lam_max)

    # ---------------------------------------------------------------- persistence
    def save(self, path: str, extra: Optional[dict] = None):
        os.makedirs(path, exist_ok=True)
        torch.save(dict(actor=self.actor.state_dict(), qr=self.qr.state_dict(), qc=self.qc.state_dict(),
                        qr_t=self.qr_t.state_dict(), qc_t=self.qc_t.state_dict(),
                        log_alpha=self.log_alpha.detach().cpu(), lam=self.lam,
                        opt_a=self.opt_a.state_dict(), opt_qr=self.opt_qr.state_dict(),
                        opt_qc=self.opt_qc.state_dict(), opt_alpha=self.opt_alpha.state_dict()),
                   os.path.join(path, 'agent.pt'))
        meta = dict(s_dim=self.s_dim, a_dim=self.a_dim, n_costs=self.k, limits=self.limits.tolist(),
                    cost_names=self.cost_names, lam=self.lam.tolist(), hparams=self.hparams)
        meta.update(extra or {})
        with open(os.path.join(path, 'agent.json'), 'w') as f:
            json.dump(meta, f, indent=1)

    def load(self, path: str, eval_only: bool = False):
        ck = torch.load(os.path.join(path, 'agent.pt'), map_location=self.dev, weights_only=False)
        self.actor.load_state_dict(ck['actor'])
        self.qr.load_state_dict(ck['qr']); self.qc.load_state_dict(ck['qc'])
        self.qr_t.load_state_dict(ck['qr_t']); self.qc_t.load_state_dict(ck['qc_t'])
        with torch.no_grad():
            self.log_alpha.copy_(ck['log_alpha'].to(self.dev))
        self.lam = np.asarray(ck['lam'], dtype=float)
        if not eval_only:
            self.opt_a.load_state_dict(ck['opt_a']); self.opt_qr.load_state_dict(ck['opt_qr'])
            self.opt_qc.load_state_dict(ck['opt_qc']); self.opt_alpha.load_state_dict(ck['opt_alpha'])
        if eval_only:
            self.actor.eval()

    @classmethod
    def from_checkpoint(cls, path: str, device='cpu') -> 'ConstrainedSAC':
        with open(os.path.join(path, 'agent.json')) as f:
            m = json.load(f)
        hp = m['hparams']
        ag = cls(m['s_dim'], m['a_dim'], m['n_costs'], m['limits'], hidden=tuple(hp['hidden']),
                 cost_names=m['cost_names'], device=device, buffer=1)
        ag.load(path, eval_only=True)
        return ag
