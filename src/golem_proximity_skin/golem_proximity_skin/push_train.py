"""Train the arm push-away policy (push_policy.PushPolicy) on arm_push episodes, with DAgger.

    python3 -m golem_proximity_skin.push_train data/arm_push_golem_v1 [data/arm_push_golem_v1_dagger1 ...] \
        --out ~/GOLEM-skins/policies/arm_push_v1

Episodes come from the GOLEM sim (arm_push_golem via policies/run_arm_push_collect.sh).
Each is replayed through ChipFilter (the robot's own feature code) from its raw readings,
calibration frames first; the label is the expert's push rate at that frame in units of
V_OUT. One network serves both arms: the right arm is mirrored into the left's frame
(push_policy.arm_input), which keeps a back-facing chip's direction correct. A DAgger
round is a collector run with --policy (the policy drives the GOLEM sim, the expert
labels), then a refit on every directory.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from .push_policy import (ELBOW, ELBOW_FROM_PITCH, MIRROR_Q, N_CHIPS, N_FEAT, PITCH, STACK, V_OUT, ChipFilter, arm_input, input_size)

HIDDEN = (256, 256)


def episode_xy(path):
    """(X (T*2, D), Y (T*2, 2), active (T*2,)) for one episode."""
    z = np.load(path)
    filt = ChipFilter()
    for c in z['cal']:
        filt.calibrate(c)
    T = len(z['t'])
    X = np.zeros((T, 2, input_size()), np.float32)
    stack = []
    for f in range(T):
        t = float(z['t'][f])
        filt.update(z['readings'][f], z['fresh'][f], t)
        feat = filt.features(t)
        stack = (stack + [feat])[-STACK:]
        while len(stack) < STACK:
            stack.insert(0, feat)
        fs = np.stack(stack)
        for a in range(2):
            X[f, a] = arm_input(fs, z['q'][f], z['qd'][f], z['off'][f], a)
    Y = (z['rate_expert'] / V_OUT).astype(np.float32)
    # Episodes were labeled by the expert before its pitch sign was corrected: that
    # sign swung the arm toward the return. Negate pitch so the label points away.
    Y[:, :, 0] *= -1.0
    Y[:, 1] *= MIRROR_Q[[PITCH, ELBOW]]          # the right arm's input is mirrored
    # Older episodes recorded no elbow. The forearm joint follows the shoulder,
    # same direction, so the forearm itself swings and does not stay straight.
    if np.abs(Y[:, :, 1]).max() < 1e-3:
        Y[:, :, 1] = np.clip(Y[:, :, 0] * (V_OUT[0] / V_OUT[1]) * ELBOW_FROM_PITCH, -1.0, 1.0)
    active = np.abs(Y).max(-1) > 0.02
    return X.reshape(T * 2, -1), Y.reshape(T * 2, 2), active.reshape(-1)


def build(data_dirs, cache, workers=20):
    paths = sorted(p for d in data_dirs for p in glob.glob(os.path.join(d, 'episode_*.npz')))
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z['paths']) == paths:
            return z['X'], z['Y'], z['A'], z['ep'], paths
    t0 = time.time()
    with get_context('spawn').Pool(workers) as pool:
        parts = pool.map(episode_xy, paths, chunksize=8)
    X = np.concatenate([p[0] for p in parts])
    Y = np.concatenate([p[1] for p in parts])
    A = np.concatenate([p[2] for p in parts])
    ep = np.concatenate([np.full(len(p[0]), i, np.int32) for i, p in enumerate(parts)])
    print(f'[push_train] {len(paths)} episodes, {len(X)} samples, {A.mean():.1%} active, '
          f'{time.time() - t0:.0f} s', flush=True)
    if cache:
        np.savez(cache, X=X, Y=Y, A=A, ep=ep, paths=np.array(paths))
    return X, Y, A, ep, paths


def fit(X, Y, A, ep, out, epochs=40, seed=0, log=print):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(seed)
    eps = np.unique(ep)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    val = np.isin(ep, list(val_eps))
    mu = X[~val].mean(0)
    sd = X[~val].std(0) + 1e-3
    layers, d = [], X.shape[1]
    for h in HIDDEN:
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers += [nn.Linear(d, 2)]
    net = nn.Sequential(*layers).to(dev)
    tx = lambda a: torch.as_tensor(a, device=dev)       # noqa: E731
    Xt, Yt = tx((X - mu) / sd), tx(Y)
    W = tx(np.where(A, 4.0, 1.0).astype(np.float32))
    tr_idx = np.flatnonzero(~val)
    va_idx = tx(np.flatnonzero(val))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bs = 2048
    best, best_state = np.inf, None
    for e in range(epochs):
        net.train()
        perm = tx(rng.permutation(tr_idx))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = Xt[b] + 0.02 * torch.randn_like(Xt[b])
            pred = torch.tanh(net(xb))
            loss = (W[b, None] * nn.functional.smooth_l1_loss(pred, Yt[b], reduction='none', beta=0.1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pv = torch.tanh(net(Xt[va_idx]))
            yv = Yt[va_idx]
            mae = (pv - yv).abs().mean().item()
            act = tx(A)[va_idx]
            mae_act = (pv[act] - yv[act]).abs().mean().item() if act.any() else 0.0
            quiet = (~act)
            false = (pv[quiet].abs().max(-1).values > 0.1).float().mean().item() if quiet.any() else 0.0
            sgn = ((torch.sign(pv[act, 0]) == torch.sign(yv[act, 0])) | (yv[act, 0].abs() < 0.05)).float().mean().item()
        if mae < best:
            best = mae
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if e % 5 == 0 or e == epochs - 1:
            log(f'  epoch {e:3d}  val mae {mae:.4f}  active {mae_act:.4f}  pitch sign {sgn:.3f}  '
                f'false push {false:.4f}')
    net.load_state_dict(best_state)
    os.makedirs(out, exist_ok=True)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    np.savez(os.path.join(out, 'policy.npz'), mu=mu.astype(np.float32), sd=sd.astype(np.float32),
             **{f'W{i}': m.weight.detach().cpu().numpy() for i, m in enumerate(lin)},
             **{f'b{i}': m.bias.detach().cpu().numpy() for i, m in enumerate(lin)})
    cfg = {'n_layers': len(lin), 'hidden': list(HIDDEN), 'input': int(X.shape[1]), 'stack': STACK,
           'n_chips': N_CHIPS, 'n_feat': N_FEAT, 'v_out': V_OUT.tolist(), 'val_mae': best,
           'samples': int(len(X)), 'episodes': int(len(eps))}
    json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', nargs='+', help='GOLEM-sim episode directories')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--workers', type=int, default=20)
    args = ap.parse_args(argv)
    out = os.path.expanduser(args.out)
    dirs = [os.path.expanduser(d) for d in args.data]
    X, Y, A, ep, _ = build(dirs, os.path.join(dirs[-1], 'xy_cache.npz'), args.workers)
    fit(X, Y, A, ep, out, args.epochs)
    print(f'[push_train] wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
