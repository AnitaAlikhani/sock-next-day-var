"""Shared helpers for the two junction tests (the junction = the place where the 5 known days end and the
generated days begin).  The helpers read the public SOCK code, saved generators and a CSV of daily returns."""
import sys, glob
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

N_COND, N_GEN = 5, 64


def add_repo(repo):
    p = repo.rstrip("/") + "/src"
    if p not in sys.path:
        sys.path.insert(0, p)


def load_gen(repo, ckpt, device="cpu"):
    """Returns (generator, mean[3], scale[3], config dict).
    Reads the optional start settings (settle, initial_noise_dim, context_noise, bottleneck) if the checkpoint has them."""
    add_repo(repo)
    import sock_variants as sv
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    G = sv.make_class(repo)
    g = G(dim=len(ck["mean"]), hidden_dim=int(ck["hidden_dim"]), n_cond_steps=int(ck["n_cond_steps"]),
          initial_noise_dim=ck.get("initial_noise_dim"), settle=int(ck.get("settle", 0) or 0),
          context_noise=float(ck.get("context_noise", 0) or 0), bottleneck=int(ck.get("bottleneck", 0) or 0),
          bottleneck_noise=float(ck.get("bottleneck_noise", 0) or 0))
    g.load_state_dict(ck["state_dict"])
    cfg = dict(ck.get("configuration", {})); cfg.setdefault("variant", ck.get("variant", "as trained"))
    return g.eval().to(device), np.asarray(ck["mean"], float), np.asarray(ck["scale"], float), cfg


def make_sock(repo, cfg, n_steps=N_COND + N_GEN, dim=3, device="cpu"):
    """The feature map exactly as scripts/train.py builds it, with the settings stored in the checkpoint."""
    add_repo(repo)
    from sock.sock import SOCK
    return SOCK(num_channels=dim, k=int(cfg["kernels_per_group"]), mix_dim=int(cfg["mix_dim"]),
                kernel_len=int(cfg["kernel_length"]), kernel_width=int(cfg["kernel_width"]), scale_features=True,
                augmentations=list(cfg["augmentations"]), pooling=cfg["pooling"], softmax_temp=float(cfg["temperature"]),
                device=device, n_steps=n_steps)


@torch.no_grad()
def run(g, x0, n_steps, h0=None, init_noise=None, z=None):
    """Same computation as Generator.forward, but returns the inner quantities and lets the caller set
    the starting state h0 or the noise.  x0: [B, 5, 3] in the generator's (standardised) units."""
    bs, dev = x0.size(0), x0.device
    if h0 is None:
        if hasattr(g, "initial_state"):
            h0 = g.initial_state(x0, init_noise=init_noise)        # includes the silent days, if any
        else:
            if init_noise is None:
                init_noise = torch.randn((bs, g.initial_noise_dim), device=dev)
            h0 = g.initial_state_generator(torch.cat((x0.flatten(start_dim=1), init_noise), dim=-1))
    if z is None:
        z = torch.randn((bs, n_steps, g.noise_dim), device=dev)
    zin, zskip = g.proj_in(z).chunk(2, dim=-1)
    zin = F.silu(zin)
    h, _ = g.rnn(zin, h0.unsqueeze(0))                 # h[:, t] = state after generated day t+1
    gate = g.gate(h)
    x = g.proj_out(h + g.alpha * gate * zskip)         # generated days, [B, n_steps, 3]
    return dict(x=x, h=h, h0=h0, gate=gate, state_part=g.proj_out(h))


def check_run_equals_forward(g, x0, n_steps=N_GEN, seed=123):
    torch.manual_seed(seed); a = g(x0, n_steps=n_steps)[:, x0.size(1):]
    torch.manual_seed(seed); b = run(g, x0, n_steps)["x"]
    return float((a - b).abs().max())


def load_returns(csv):
    return pd.read_csv(csv, parse_dates=[0], index_col=0)


def complete_windows(arr, length):
    """All stretches of `length` consecutive rows without a missing value. Returns (windows [N,length,d], start rows)."""
    ok = np.isfinite(arr).all(axis=1)
    run_len = np.zeros(len(arr), int)
    c = 0
    for i, v in enumerate(ok):
        c = c + 1 if v else 0
        run_len[i] = c
    ends = np.where(run_len >= length)[0]
    starts = ends - length + 1
    return np.stack([arr[s:s + length] for s in starts]), starts


def ckpts(pattern):
    out = sorted(glob.glob(pattern))
    if not out:
        raise SystemExit(f"no checkpoint matches {pattern}")
    return out
