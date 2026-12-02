"""Acceptance tests for an arm push-away policy (push_policy.PushPolicy).

    python3 -m golem_proximity_skin.push_accept ~/GOLEM-skins/policies/arm_push_v1 \
        [--golem-expert data/arm_push_golem_test_expert --golem-policy data/arm_push_golem_test_policy]

1. sweep: each live chip (the real suit's sockets) alone sees a hand-sized patch
   closing from 300 mm to 25 mm at three arm poses. The pitch rate must push the way
   the expert does (front chip -> back), grow as the patch closes, and leave the
   other arm still.
2. quiet: nothing, far clutter (0.7-3 m) and a patch at 400 mm move nothing.
3. stuck: a chip with ~20 zones stuck at 1-12 mm, calibrated or not, moves nothing.
4. dropout: a chip sees a patch at 60 mm, then its board goes silent for 0.6 s: the
   push never reverses and the other arm stays still.
5. closed loop: two GOLEM-sim collector runs over the same held-out seeds, one driven
   by the expert and one by the policy: push direction agreement, false motion, clearance.
Writes accept.json next to the policy; exit 1 when a check fails.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from .push_policy import (N_CHIPS, PITCH, SIDES, STACK, V_OUT, PushIntegrator, PushPolicy, PushRunner,
                          arm_sockets)

PATCH = [18, 19, 20, 26, 27, 28, 34, 35, 36, 42, 43, 44]     # zones of a hand ~10 cm across at 10 cm


def _poses():
    """The debug pose the policy is trained from, plus small jitters of it."""
    from .arm_push import DEBUG_ARMS
    a = DEBUG_ARMS.copy()
    b = DEBUG_ARMS.copy()
    b[[PITCH, 7 + PITCH, 3, 10]] += np.array([0.03, -0.03, -0.03, 0.03])
    return {'debug': a, 'debug_jitter': b}


def _frames(d_mm, chip, a, rng, n=1):
    r = np.zeros((n, 2, N_CHIPS, 64), np.uint16)
    for k in range(n):
        z = rng.random(len(PATCH)) > 0.45                    # about half of a hand's zones return
        r[k, a, chip, np.array(PATCH)[z]] = np.clip(d_mm + rng.normal(0, 3, z.sum()), 1, None)
    return r


def _run(runner, frames, q14, fresh=None, t0=0.0, dt=0.08):
    out = []
    for k, r in enumerate(frames):
        f = np.ones((2, N_CHIPS), bool) if fresh is None else fresh[k]
        out.append(runner.rate(r, f, q14, np.zeros(14), np.zeros((2, 2)), t0 + k * dt))
    return np.array(out)


def _fresh_runner(policy, live):
    rn = PushRunner(policy)
    empty = np.zeros((2, N_CHIPS, 64), np.uint16)
    for _ in range(10):
        rn.filter.calibrate(empty)
    rn.filter.update(empty, live, -1.0)
    return rn


def sweep(policy, expert_factory, live, rng):
    from .arm_push import ArmPushExpert
    res = {'cases': [], 'fail': []}
    dists = [300, 220, 160, 110, 70, 40, 25]
    for pname, q in _poses().items():
        ex = expert_factory()
        for a in range(2):
            for c in np.flatnonzero(live[a]):
                ex.reset()
                er = []
                tt = 0.0
                for d in dists:
                    for r in _frames(d, c, a, rng, 3):
                        e = ex.step(r, np.ones((2, N_CHIPS), bool), q, tt, 0.08)
                        tt += 0.08
                    er.append(e)
                er = np.array(er)
                pr = []
                for d in dists:
                    rn = _fresh_runner(policy, live)
                    pr.append(_run(rn, _frames(d, c, a, rng, STACK + 2), q)[-1])
                pr = np.array(pr)
                # side-facing chips barely push (and either way): only a clear expert push sets a direction
                e_near = float(er[-3:, a, 0].mean())
                want = np.sign(e_near) if abs(e_near) > 0.1 else 0.0
                near = pr[-3:, a, 0]
                ok_dir = bool(want == 0 or ((np.sign(near) == want).sum() >= 2 and not (np.sign(near) == -want).any()))
                mag = np.abs(pr[:, a, 0])
                ok_mono = bool((np.diff(mag) >= -0.08).all())
                other = float(np.abs(pr[:, 1 - a]).max())
                case = dict(pose=pname, arm=SIDES[a], chip='%s/%d' % arm_sockets(SIDES[a])[c],
                            expert_pitch=er[:, a, 0].round(3).tolist(), policy_pitch=pr[:, a, 0].round(3).tolist(),
                            policy_elbow=pr[:, a, 1].round(3).tolist(), other_arm=round(other, 3),
                            direction_ok=bool(ok_dir), monotonic=ok_mono, still_other=other < 0.05)
                res['cases'].append(case)
                if not (ok_dir and ok_mono and other < 0.05):
                    res['fail'].append(case)
    return res


def smooth(policy, live, rng):
    """The push grows with closeness and its frame-to-frame change stays small: distance
    steps of 15 mm, the size of one noisy reading."""
    q = _poses()['debug']
    out, fails = {}, []
    dists = list(range(300, 20, -15))
    for a in range(2):
        for c in np.flatnonzero(live[a])[:6]:
            rn = _fresh_runner(policy, live)
            frames = [_frames(d, c, a, rng)[0] for d in dists]
            r = _run(rn, frames, q)[:, a, 0]
            step = float(np.abs(np.diff(r)).max())
            key = f'{SIDES[a]} {"%s/%d" % arm_sockets(SIDES[a])[c]}'
            out[key] = {'pitch': np.round(r, 3).tolist(), 'max_step': round(step, 3)}
            if step > 0.12:
                fails.append(key)
    return {'cases': out, 'fail': fails}


def quiet(policy, live, rng):
    q = _poses()['debug']
    fails = []
    tests = {'nothing': lambda: np.zeros((2, N_CHIPS, 64), np.uint16),
             'far clutter': lambda: np.where(rng.random((2, N_CHIPS, 64)) < 0.4,
                                             rng.integers(700, 3000, (2, N_CHIPS, 64)), 0).astype(np.uint16) * live[..., None],
             'patch 400 mm': lambda: sum(_frames(400, c, a, rng)[0] for a in range(2) for c in np.flatnonzero(live[a]))}
    out = {}
    for name, gen in tests.items():
        rn = _fresh_runner(policy, live)
        frames = [gen() for _ in range(40)]
        r = _run(rn, frames, q)
        integ = PushIntegrator(q)
        for x in r:
            integ.step(x, 0.08)
        peak = float(np.abs(r).max())
        out[name] = {'max_rate': round(peak, 3), 'max_offset': round(float(np.abs(integ.off).max()), 3)}
        if np.abs(integ.off).max() > 0.02:
            fails.append(name)
    return {'cases': out, 'fail': fails}


def stuck(policy, live, rng):
    q = _poses()['debug']
    out, fails = {}, []
    for a in range(2):
        for c in np.flatnonzero(live[a])[:4]:
            z = rng.choice(64, 20, replace=False)
            for calibrated in (True, False):
                rn = PushRunner(policy)
                st = np.zeros((2, N_CHIPS, 64), np.uint16)
                st[a, c, z] = rng.integers(1, 13, 20)
                for _ in range(25):
                    rn.filter.calibrate(st if calibrated else np.zeros_like(st))
                r = _run(rn, [st] * 40, q)
                key = f'{SIDES[a]} {"%s/%d" % arm_sockets(SIDES[a])[c]} {"cal" if calibrated else "uncal"}'
                out[key] = round(float(np.abs(r).max()), 3)
                if np.abs(r).max() > 0.05:
                    fails.append(key)
    return {'cases': out, 'fail': fails}


def dropout(policy, live, rng):
    q = _poses()['debug']
    out, fails = {}, []
    for a in range(2):
        for c in np.flatnonzero(live[a])[:4]:
            rn = _fresh_runner(policy, live)
            seen = _frames(60, c, a, rng, 8)
            silent = np.repeat(seen[-1:], 8, 0)
            fresh = np.ones((16, 2, N_CHIPS), bool)
            fresh[8:, a, c] = False
            r = _run(rn, np.concatenate([seen, silent]), q, fresh)
            s0 = np.sign(r[7, a, 0])
            flip = bool(s0 != 0 and (np.sign(r[8:, a, 0]) == -s0).any())
            other = float(np.abs(r[:, 1 - a]).max())
            key = f'{SIDES[a]} {"%s/%d" % arm_sockets(SIDES[a])[c]}'
            out[key] = {'pitch': r[:, a, 0].round(3).tolist(), 'flip': flip, 'other_arm': round(other, 3)}
            if flip or other > 0.05:
                fails.append(key)
    return {'cases': out, 'fail': fails}


def _golem_episodes(d):
    out = {}
    for p in glob.glob(os.path.join(os.path.expanduser(d), 'episode_*.npz')):
        z = np.load(p)
        out[int(z['seed'])] = (z['off'], z['clear'])
    return out


def closed_loop(expert_dir, policy_dir):
    """Compare two GOLEM-sim collector runs over the same seeds: one expert-driven, one
    run with --policy (same probe plans, start poses and live sockets per seed)."""
    E, P = _golem_episodes(expert_dir), _golem_episodes(policy_dir)
    rows = [(s, *E[s], *P[s]) for s in sorted(set(E) & set(P))]
    agree, pushed, false, clear_e, clear_p, n_quiet = 0, 0, 0, [], [], 0
    per = []
    for seed, oe, ce, op, cp in rows:
        for a in range(2):
            pe = oe[:, a, 0][np.abs(oe[:, a, 0]).argmax()]
            pp = op[:, a, 0][np.abs(op[:, a, 0]).argmax()]
            if abs(pe) > 0.1:
                pushed += 1
                agree += int(np.sign(pp) == np.sign(pe) and abs(pp) > 0.05)
            elif abs(pe) < 0.03:
                n_quiet += 1
                false += int(abs(pp) > 0.1)
            per.append(dict(seed=seed, arm=SIDES[a], expert_peak=round(float(pe), 3), policy_peak=round(float(pp), 3)))
        clear_e.append(float(ce.min()))
        clear_p.append(float(cp.min()))
    return {'episodes': len(rows), 'arm_pushes': pushed, 'direction_agree': agree / max(pushed, 1),
            'quiet_arms': n_quiet, 'false_motion': false / max(n_quiet, 1),
            'min_clear_expert_median': float(np.median(clear_e)), 'min_clear_policy_median': float(np.median(clear_p)),
            'per_arm': per}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('policy')
    ap.add_argument('--golem-expert', default='', help='GOLEM collector run, expert driving')
    ap.add_argument('--golem-policy', default='', help='GOLEM collector run, same seeds, --policy driving')
    args = ap.parse_args(argv)
    from .arm_push import ArmPushExpert, ChipKinematics, arm_layout_path, real_live
    from .layout import load_layout
    pdir = os.path.expanduser(args.policy)
    cfg_path = os.path.join(pdir, 'config.json')
    kind = json.load(open(cfg_path, encoding='utf-8')).get('kind') if os.path.isfile(cfg_path) else ''
    if kind in ('act', 'flow'):
        from .push_alt import PushAlt
        policy = PushAlt(pdir)
    else:
        policy = PushPolicy(pdir)
    live = real_live()
    rng = np.random.default_rng(0)
    layout = load_layout(arm_layout_path(os.path.join(os.path.expanduser('~'), '.cache', 'arm_push')))
    kin = ChipKinematics(layout)
    report = {}
    report['sweep'] = sweep(policy, lambda: ArmPushExpert(kin), live, rng)
    report['smooth'] = smooth(policy, live, rng)
    report['quiet'] = quiet(policy, live, rng)
    report['stuck'] = stuck(policy, live, rng)
    report['dropout'] = dropout(policy, live, rng)
    for k in ('sweep', 'smooth', 'quiet', 'stuck', 'dropout'):
        n = len(report[k]['cases'])
        print(f'[accept] {k:8s} {n - len(report[k]["fail"])}/{n} pass', flush=True)
        for f in report[k]['fail'][:12]:
            print(f'           FAIL {f}', flush=True)
    if args.golem_expert and args.golem_policy:
        cl = closed_loop(args.golem_expert, args.golem_policy)
        report['closed_loop'] = cl
        print(f'[accept] closed loop: {cl["arm_pushes"]} arm pushes, direction agrees {cl["direction_agree"]:.1%}; '
              f'{cl["quiet_arms"]} quiet arms, false motion {cl["false_motion"]:.1%}; median min clearance '
              f'expert {cl["min_clear_expert_median"]:.3f} m, policy {cl["min_clear_policy_median"]:.3f} m', flush=True)
    ok = all(not report[k]['fail'] for k in ('sweep', 'smooth', 'quiet', 'stuck', 'dropout'))
    if 'closed_loop' in report:
        ok = ok and report['closed_loop']['direction_agree'] >= 0.9 and report['closed_loop']['false_motion'] <= 0.05
    report['pass'] = ok
    with open(os.path.join(pdir, 'accept.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(f'[accept] {"PASS" if ok else "FAIL"}  -> {os.path.join(pdir, "accept.json")}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
