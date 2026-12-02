"""ACT and flow-matching policies for the same arm push-away task as the MLP.

Both read the MLP's 576-number arm input and predict the same pitch and elbow
rate. They also predict a short chunk of later rates, which is what makes them
an action-chunking model and a flow model rather than another MLP. The rate
used on the robot is the first step of that chunk, so the integrator, the
direction hold, and the 100 Hz shaper are unchanged.

    python3 -m golem_proximity_skin.push_alt train --kind act  --out ~/GOLEM-skins/policies/arm_push_act
    python3 -m golem_proximity_skin.push_alt train --kind flow --out ~/GOLEM-skins/policies/arm_push_flow
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .push_policy import V_OUT

CHUNK = 8
Z_DIM = 16
D_MODEL = 128
FLOW_STEPS = 4
# Pitch scale matches arm_push_s2. The elbow scale is 0: s2's deployed rate
# stays at zero on the elbow, and the smooth motion is a shoulder swing.
# Training still sees the elbow label. Only the rate sent onward is pitch.
DEPLOY_V = [0.45, 0.0]


def _chunks(Y, ep, K=CHUNK):
    """Future rates for one arm. Rows inside an episode alternate left, right."""
    C = np.empty((len(Y), K, 2), np.float32)
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        for arm in (0, 1):
            ix = idx[arm::2]
            for k in range(K):
                n = len(ix) - k
                if n <= 0:
                    C[ix, k] = Y[ix[-1]]
                else:
                    C[ix[:n], k] = Y[ix[k:k + n]]
                    if n < len(ix):
                        C[ix[n:], k] = Y[ix[-1]]
    return C


def _sin_time(t, n=16):
    import torch
    half = n // 2
    freq = torch.exp(-np.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = t[:, None] * freq[None, :]
    return torch.cat([ang.sin(), ang.cos()], -1)


class _ACT:
    def __init__(self, torch, d_in):
        nn = torch.nn
        self.nn = nn
        self.enc = nn.Sequential(nn.Linear(d_in, D_MODEL), nn.SiLU(), nn.Linear(D_MODEL, D_MODEL), nn.SiLU())
        self.post = nn.Linear(D_MODEL + CHUNK * 2, Z_DIM * 2)
        self.prior = nn.Linear(D_MODEL, Z_DIM * 2)
        self.query = nn.Parameter(torch.randn(CHUNK, D_MODEL) * 0.02)
        self.z_proj = nn.Linear(Z_DIM, D_MODEL)
        layer = nn.TransformerDecoderLayer(
            D_MODEL, nhead=4, dim_feedforward=256, dropout=0.0,
            batch_first=True, activation='gelu', norm_first=True)
        self.dec = nn.TransformerDecoder(layer, num_layers=2)
        self.head = nn.Linear(D_MODEL, 2)

    def modules(self):
        return [self.enc, self.post, self.prior, self.z_proj, self.dec, self.head]

    def to(self, dev):
        import torch
        for m in self.modules():
            m.to(dev)
        self.query = torch.nn.Parameter(self.query.detach().to(dev))
        return self

    def parameters(self):
        import torch
        return list(self.enc.parameters()) + list(self.post.parameters()) + list(self.prior.parameters()) \
            + [self.query] + list(self.z_proj.parameters()) + list(self.dec.parameters()) + list(self.head.parameters())

    def train(self, flag=True):
        for m in self.modules():
            m.train(flag)

    def eval(self):
        self.train(False)

    def state_dict(self):
        return {
            'enc': self.enc.state_dict(), 'post': self.post.state_dict(), 'prior': self.prior.state_dict(),
            'query': self.query.detach().cpu(), 'z_proj': self.z_proj.state_dict(),
            'dec': self.dec.state_dict(), 'head': self.head.state_dict(),
        }

    def load_state_dict(self, s):
        import torch
        self.enc.load_state_dict(s['enc'])
        self.post.load_state_dict(s['post'])
        self.prior.load_state_dict(s['prior'])
        self.query = torch.nn.Parameter(s['query'])
        self.z_proj.load_state_dict(s['z_proj'])
        self.dec.load_state_dict(s['dec'])
        self.head.load_state_dict(s['head'])

    def _decode(self, h, z):
        import torch
        mem = (h + self.z_proj(z)).unsqueeze(1)
        q = self.query.unsqueeze(0).expand(h.shape[0], -1, -1)
        return torch.tanh(self.head(self.dec(q, mem)))

    def loss(self, x, chunk):
        import torch
        h = self.enc(x)
        mu_p, lv_p = self.prior(h).chunk(2, -1)
        mu_q, lv_q = self.post(torch.cat([h, chunk.reshape(len(x), -1)], -1)).chunk(2, -1)
        z = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * lv_q.clamp(-8, 8))
        pred = self._decode(h, z)
        rec = torch.nn.functional.smooth_l1_loss(pred, chunk, beta=0.1)
        var_q, var_p = lv_q.exp(), lv_p.exp()
        kl = (0.5 * ((var_q + (mu_q - mu_p) ** 2) / var_p.clamp_min(1e-6) - 1 + lv_p - lv_q)).sum(-1).mean()
        return rec + 0.02 * kl, pred

    def act(self, x):
        h = self.enc(x)
        mu_p, _lv = self.prior(h).chunk(2, -1)
        return self._decode(h, mu_p)


class _Flow:
    def __init__(self, torch, d_in):
        nn = torch.nn
        self.enc = nn.Sequential(nn.Linear(d_in, D_MODEL), nn.SiLU(), nn.Linear(D_MODEL, D_MODEL), nn.SiLU())
        self.time = nn.Sequential(nn.Linear(16, D_MODEL), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(D_MODEL + CHUNK * 2, D_MODEL), nn.SiLU(),
            nn.Linear(D_MODEL, D_MODEL), nn.SiLU(),
            nn.Linear(D_MODEL, CHUNK * 2))

    def modules(self):
        return [self.enc, self.time, self.net]

    def to(self, dev):
        for m in self.modules():
            m.to(dev)
        return self

    def parameters(self):
        return list(self.enc.parameters()) + list(self.time.parameters()) + list(self.net.parameters())

    def train(self, flag=True):
        for m in self.modules():
            m.train(flag)

    def eval(self):
        self.train(False)

    def state_dict(self):
        return {'enc': self.enc.state_dict(), 'time': self.time.state_dict(), 'net': self.net.state_dict()}

    def load_state_dict(self, s):
        self.enc.load_state_dict(s['enc'])
        self.time.load_state_dict(s['time'])
        self.net.load_state_dict(s['net'])

    def velocity(self, x, xt, t):
        import torch
        h = self.enc(x) + self.time(_sin_time(t))
        v = self.net(torch.cat([h, xt.reshape(len(x), -1)], -1))
        return v.reshape(xt.shape)

    def loss(self, x, chunk):
        import torch
        noise = torch.randn_like(chunk)
        t = torch.rand(len(x), device=x.device)
        xt = (1 - t)[:, None, None] * noise + t[:, None, None] * chunk
        pred = self.velocity(x, xt, t)
        return torch.nn.functional.mse_loss(pred, chunk - noise), None

    def act(self, x):
        import torch
        a = torch.zeros(len(x), CHUNK, 2, device=x.device)
        dt = 1.0 / FLOW_STEPS
        for i in range(FLOW_STEPS):
            t = torch.full((len(x),), i * dt, device=x.device)
            a = a + dt * self.velocity(x, a, t)
        return a.clamp(-1, 1)


class PushAlt:
    """Numpy-facing policy. __call__(x) returns the current rate in tanh units, shape (..., 2)."""

    def __init__(self, path):
        import torch
        self.torch = torch
        cfg = json.load(open(os.path.join(path, 'config.json'), encoding='utf-8'))
        w = np.load(os.path.join(path, 'norm.npz'))
        blob = torch.load(os.path.join(path, 'model.pt'), map_location='cpu', weights_only=True)
        d_in = int(cfg['input'])
        self.kind = cfg['kind']
        self.net = _ACT(torch, d_in) if self.kind == 'act' else _Flow(torch, d_in)
        self.net.load_state_dict(blob)
        self.net.to('cpu')
        self.net.eval()
        self.mu = w['mu'].astype(np.float32)
        self.sd = w['sd'].astype(np.float32)
        # Elbow stays still, as it does for s2. The pitch rate then goes through
        # the same deadband, direction hold, and 100 Hz shaper as the MLP.
        self.v_out = np.asarray(DEPLOY_V, np.float64)
        self.cfg = cfg

    def __call__(self, x):
        import torch
        x = np.asarray(x, np.float32)
        flat = x.reshape(-1, x.shape[-1])
        xt = torch.as_tensor((flat - self.mu) / self.sd)
        with torch.no_grad():
            chunk = self.net.act(xt).detach().cpu().numpy()
        now = chunk[:, 0]
        now[:, 1] = 0.0
        return now.reshape(x.shape[:-1] + (2,))


def _split(ep, seed=0):
    rng = np.random.default_rng(seed)
    eps = np.unique(ep)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    val = np.isin(ep, list(val_eps))
    return val


def train(kind, data_dir, out, epochs=30, seed=0):
    import torch
    cache = os.path.join(os.path.expanduser(data_dir), 'xy_cache.npz')
    z = np.load(cache, allow_pickle=True)
    X, Y, A, ep = z['X'], z['Y'], z['A'], z['ep']
    C = _chunks(Y, ep)
    val = _split(ep, seed)
    mu = X[~val].mean(0).astype(np.float32)
    sd = (X[~val].std(0) + 1e-3).astype(np.float32)
    torch.manual_seed(seed)
    dev = 'cpu'
    net = _ACT(torch, X.shape[1]) if kind == 'act' else _Flow(torch, X.shape[1])
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt = torch.as_tensor((X - mu) / sd)
    Ct = torch.as_tensor(C)
    W = torch.as_tensor(np.where(A, 4.0, 1.0).astype(np.float32))
    tr = np.flatnonzero(~val)
    va = np.flatnonzero(val)
    rng = np.random.default_rng(seed)
    bs = 1024
    best, best_state, best_mae = np.inf, None, None
    for e in range(epochs):
        net.train()
        perm = rng.permutation(tr)
        total = 0.0
        nbat = 0
        for i in range(0, len(perm), bs):
            b = torch.as_tensor(perm[i:i + bs])
            xb = Xt[b] + 0.02 * torch.randn_like(Xt[b])
            loss, _ = net.loss(xb, Ct[b])
            # Quiet frames are most of the data. Weight a real push so the sign is learned.
            loss = loss * (W[b].mean() / 4.0 + 0.75)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nbat += 1
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = net.act(Xt[va])[:, 0]
            yv = Ct[va][:, 0]
            mae = (pred - yv).abs().mean().item()
            act = torch.as_tensor(A[va])
            pitch_ok = ((torch.sign(pred[act, 0]) == torch.sign(yv[act, 0])) | (yv[act, 0].abs() < 0.05)).float().mean().item()
        if mae < best:
            best, best_state, best_mae = mae, net.state_dict(), mae
        if e % 5 == 0 or e == epochs - 1:
            print(f'  [{kind}] epoch {e:3d}  train {total / max(nbat, 1):.4f}  '
                  f'val mae {mae:.4f}  pitch sign {pitch_ok:.3f}', flush=True)
    net.load_state_dict(best_state)
    os.makedirs(out, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(out, 'model.pt'))
    np.savez(os.path.join(out, 'norm.npz'), mu=mu, sd=sd)
    cfg = {
        'kind': kind, 'input': int(X.shape[1]), 'chunk': CHUNK, 'z_dim': Z_DIM,
        'd_model': D_MODEL, 'flow_steps': FLOW_STEPS, 'v_out': DEPLOY_V,
        'val_mae': best_mae, 'samples': int(len(X)), 'episodes': int(len(np.unique(ep))),
        'data': os.path.abspath(data_dir),
    }
    json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    print(f'[push_alt] wrote {out}  val mae {best_mae:.4f}', flush=True)
    return best_mae


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('--kind', choices=('act', 'flow'), required=True)
    tr.add_argument('--data', default=os.path.expanduser('~/h12-proximity-skin/data/arm_push_single'))
    tr.add_argument('--out', required=True)
    tr.add_argument('--epochs', type=int, default=30)
    args = ap.parse_args(argv)
    if args.cmd == 'train':
        train(args.kind, args.data, os.path.expanduser(args.out), args.epochs)
    return 0


if __name__ == '__main__':
    # The ACT loss branch above is rewritten in train(); this guard keeps the module importable.
    sys.exit(main())
