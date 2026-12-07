"""SOCK's generator with optional changes to how a path STARTS.  With the defaults it is the public
Generator, number for number (same weights, same random draws in the same order).

  settle = k            after the small side network has made the first memory from the 5 known days, the GRU runs
                        k silent days (driven by noise, nothing is written out).  Day 1 is written only after that.
  initial_noise_dim = n the side network gets n random numbers instead of 3.

Added for round 2 (versions against learning the training days by heart). Both act in training AND in
use, so the generator is used exactly as it was trained:

  context_noise = s     "blur": the side network sees the 5 known days with random noise of size s added (the data
                        have size 1 per market). It never sees exactly the same start twice.
  bottleneck = k        "narrow": the side network does not see the 5 known days themselves, only k numbers made
  bottleneck_noise = s  from them (each between -1 and 1), with noise of size s added. Only a little information
                        about the known days can pass: enough for "calm or stormy", not enough to tell 2,000 starts apart.
"""
import sys
import torch
import torch.nn.functional as F
from torch import nn


def make_class(repo):
    p = repo.rstrip("/") + "/src"
    if p not in sys.path:
        sys.path.insert(0, p)
    from sock.generators import Generator

    class GeneratorV(Generator):
        def __init__(self, dim, hidden_dim, n_cond_steps=1, initial_noise_dim=None, settle=0, context_noise=0.0, bottleneck=0, bottleneck_noise=0.0):
            super().__init__(dim=dim, hidden_dim=hidden_dim, n_cond_steps=n_cond_steps, initial_noise_dim=initial_noise_dim)
            self.settle = int(settle)
            self.context_noise, self.bottleneck, self.bottleneck_noise = float(context_noise or 0.0), int(bottleneck or 0), float(bottleneck_noise or 0.0)
            if self.bottleneck > 0:
                self.context_encoder = nn.Linear(dim * n_cond_steps, self.bottleneck)
                self.initial_state_generator[0] = nn.Linear(self.bottleneck + self.initial_noise_dim, hidden_dim)

        def initial_state(self, x0, init_noise=None, settle_noise=None):
            """The memory from which day 1 is written. x0: [B, n_cond, dim]."""
            bs, dev = x0.size(0), x0.device
            if init_noise is None:
                init_noise = torch.randn((bs, self.initial_noise_dim), device=dev)
            c = x0.flatten(start_dim=1)
            if self.context_noise > 0:
                c = c + self.context_noise * torch.randn_like(c)
            if self.bottleneck > 0:
                c = torch.tanh(self.context_encoder(c))
                if self.bottleneck_noise > 0:
                    c = c + self.bottleneck_noise * torch.randn_like(c)
            h0 = self.initial_state_generator(torch.cat((c, init_noise), dim=-1))
            if self.settle > 0:
                if settle_noise is None:
                    settle_noise = torch.randn((bs, self.settle, self.noise_dim), device=dev)
                zin, _ = self.proj_in(settle_noise).chunk(2, dim=-1)
                _, hT = self.rnn(F.silu(zin), h0.unsqueeze(0))
                h0 = hT[0]
            return h0

        def memories(self, x0, n_steps):
            """The first memory and the memories after each of n_steps generated days (used by the 'pull' in training)."""
            h0 = self.initial_state(x0)
            z = torch.randn((x0.size(0), n_steps, self.noise_dim), device=x0.device)
            zin, _ = self.proj_in(z).chunk(2, dim=-1)
            h, _ = self.rnn(F.silu(zin), h0.unsqueeze(0))
            return h0, h

        def forward(self, x0, n_steps):
            h0 = self.initial_state(x0)
            z = torch.randn((x0.size(0), n_steps, self.noise_dim), device=x0.device)
            z, zkip = self.proj_in(z).chunk(2, dim=-1)
            z = F.silu(z)
            h, _ = self.rnn(z, h0.unsqueeze(0))
            h = h + self.alpha * self.gate(h) * zkip
            x = self.proj_out(h)
            return torch.cat((x0, x), dim=1)

    return GeneratorV
