"""Arm push-away policy: the parts that run the same in the sim and on the real H1-2.

Numpy only (no MuJoCo, pinocchio or torch), so the robot-side wrapper imports it as is.

Per arm the policy outputs a push rate for two joints, shoulder pitch and elbow
(rad/s): something near the front of the arm swings it back (pitch +), something
behind swings it forward (pitch -), faster the closer it is. PushIntegrator turns
the rates into joint targets: it follows the push while something is near, holds
once it is gone, then returns slowly to the start pose, speed and acceleration
limited, the offset capped.

Inputs come from each arm's 20 skin sockets (shoulder 6, upper arm 6, forearm 8,
layout order; empty or dead sockets read nothing). ChipFilter reduces a socket's
8x8 frame to a few numbers: closeness of the nearest trusted return, share of
near zones, that zone's ray direction, whether a recent touch is latched, the
frame's age. A hand closer than the sensor's ~2 cm blind range reads as nothing,
so a chip that saw something under LATCH_NEAR_MM and then loses it reports a touch
for up to LATCH_S.
"""
from __future__ import annotations

import json
import os

import numpy as np

ARM_PARTS = (('shoulder', 6), ('upper_arm', 6), ('forearm', 8))
SIDES = ('left', 'right')
N_CHIPS = sum(n for _, n in ARM_PARTS)          # per arm
PITCH, ELBOW = 0, 3                             # within an arm's 7 joints
# H1-2 joints that turn the other way on the left arm (roll, yaw, wrist roll, wrist yaw)
MIRROR_Q = np.array([1, -1, -1, 1, -1, 1, -1], np.float64)
# The right socket each left socket mirrors (by FK; the suit's shoulder pockets are numbered
# the same on both sides, so 1/2 and 4/5 swap). Its own inverse.
MIRROR_CHIP = np.array([0, 2, 1, 3, 5, 4] + list(range(6, N_CHIPS)))

BLIND_MM = 20            # closer returns are not trusted (stuck chips read 1-12 mm)
FAR_MM = 600             # returns beyond this are ignored
NEAR_MM = 300            # "near" share counts zones closer than this
LATCH_NEAR_MM = 80
LATCH_S = 1.0
TOUCH_MM = 20            # a latched touch reads as this close
STALE_S = 0.5            # an older frame reads as nothing
CAL_NEAR_MM = 150        # calibration: a zone this near most of the time is masked
CAL_SHARE = 0.5

N_FEAT = 7               # per chip per frame
STACK = 4                # frames

# Offsets from the start pose (rad), and rates (rad/s, rad/s^2). Pitch + is back.
PITCH_LIM = (-0.80, 0.80)
ELBOW_LIM = (-1.00, 1.00)
V_OUT = np.array([0.45, 0.70])
V_IN = np.array([0.15, 0.20])
A_MAX = np.array([1.0, 1.2])
# Elbow rate relative to the shoulder pitch rate. Same sign: +elbow with +pitch
# folds the forearm further back, -elbow with -pitch swings it further forward.
ELBOW_FROM_PITCH = 1.4
# |elbow + shoulder pitch| is the forearm's angle from level; the elbow's gravity load
# peaks at level (~17 Nm with GOLEM's gains vs golem_safety's 16.2 Nm estop). A push never
# brings the forearm closer to level than this or than it started (the debug pose starts
# level, so any push there lowers the load).
FOREARM_DROP_MIN = 0.9
HOLD_S = 0.4
RATE_EPS = 0.02          # rad/s: a smaller push rate counts as nothing near
DEADBAND = 0.04          # rad/s: the network's smaller outputs are zeroed (it is never exactly 0)

ZONE_RES = 8
_ang = np.radians(45.0 / 2.0)
_a = np.linspace(_ang, -_ang, ZONE_RES)
_az, _el = np.meshgrid(_a, _a)
ZONE_XY = np.stack([np.sin(_az) * np.cos(_el), np.sin(_el)], -1).reshape(-1, 2)   # vl53l5cx.ZONE_RAYS x, y


def arm_sockets(side):
    """[(skin name, socket index)] of one arm, in feature order."""
    return [(f'{side}_{p}', i) for p, n in ARM_PARTS for i in range(n)]


class ChipFilter:
    """Per-chip features for both arms, frame by frame. Feed every skin frame with
    update(); features() gives (2, N_CHIPS, N_FEAT) for [left, right]."""

    def __init__(self):
        self.mask = np.zeros((2, N_CHIPS, 64), bool)       # calibrated-out zones
        self.reset()

    def reset(self):
        self.cal = []
        self.r = np.zeros((2, N_CHIPS, 64), np.uint16)
        self.t_frame = np.full((2, N_CHIPS), -np.inf)
        self.t_near = np.full((2, N_CHIPS), -np.inf)
        self.latched = np.zeros((2, N_CHIPS), bool)

    def calibrate(self, readings):
        """readings (2, N_CHIPS, 64): one frame with nothing near the arms."""
        self.cal.append(np.asarray(readings).copy())
        c = np.stack(self.cal)
        near = (c >= 1) & (c < CAL_NEAR_MM)
        self.mask = near.mean(0) > CAL_SHARE

    def update(self, readings, fresh, t):
        """readings (2, N_CHIPS, 64) mm, fresh (2, N_CHIPS) bool: rows with a new frame."""
        fresh = np.asarray(fresh, bool)
        self.r[fresh] = np.asarray(readings)[fresh]
        self.t_frame[fresh] = t
        d = self.nearest()
        lost = fresh & (d == 0)
        near = fresh & (d > 0) & (d < LATCH_NEAR_MM)
        self.t_near[near] = t
        far = fresh & (d >= LATCH_NEAR_MM)
        self.latched[far | near] = False
        self.latched[lost & (t - self.t_near < 0.3 + 1e-6)] = True
        self.latched &= (t - self.t_near) < LATCH_S

    def trusted(self):
        r = self.r
        return (r >= BLIND_MM) & (r <= FAR_MM) & ~self.mask

    def nearest(self):
        ok = self.trusted()
        return np.where(ok, self.r, np.iinfo(np.uint16).max).min(-1) * ok.any(-1)

    def features(self, t):
        ok = self.trusted()
        age = t - self.t_frame
        ok &= (age < STALE_S)[..., None]
        big = np.where(ok, self.r.astype(np.float64), np.inf)
        k = big.argmin(-1)
        d = np.take_along_axis(big, k[..., None], -1)[..., 0]
        has = np.isfinite(d)
        f = np.zeros((2, N_CHIPS, N_FEAT))
        f[..., 0] = np.where(has, np.clip(1.0 - d / FAR_MM, 0.0, 1.0), 0.0)
        f[..., 1] = (ok & (self.r < NEAR_MM)).mean(-1)
        xy = ZONE_XY[k] * has[..., None]
        f[..., 2:4] = xy
        f[0, :, 3] *= -1.0                                  # the left arm is the mirror image
        lat = self.latched & ~has
        f[..., 0] = np.where(lat, 1.0 - TOUCH_MM / FAR_MM, f[..., 0])
        f[..., 4] = lat
        f[..., 5] = np.clip(np.where(np.isfinite(age), age, STALE_S) / STALE_S, 0.0, 1.0)
        f[..., 6] = np.isfinite(self.t_frame)               # socket has ever reported
        return f


class PushIntegrator:
    """Push rates -> pitch / elbow offsets for both arms; see the module doc."""

    def __init__(self, q_start14, lo14=None, hi14=None, pose_ok=None,
                 v_out=None, v_in=None, a_max=None, hold_s=None):
        self.q0 = np.asarray(q_start14, np.float64).copy()
        self.lo = None if lo14 is None else np.asarray(lo14, np.float64)
        self.hi = None if hi14 is None else np.asarray(hi14, np.float64)
        self.pose_ok = pose_ok
        self.v_out = np.asarray(V_OUT if v_out is None else v_out, np.float64)
        self.v_in = np.asarray(V_IN if v_in is None else v_in, np.float64)
        self.a_max = np.asarray(A_MAX if a_max is None else a_max, np.float64)
        self.hold_s = HOLD_S if hold_s is None else float(hold_s)
        self.off = np.zeros((2, 2))
        self.vel = np.zeros((2, 2))
        self.clear = np.full(2, np.inf)

    def limits(self, a):
        lo = np.array([PITCH_LIM[0], ELBOW_LIM[0]])
        hi = np.array([PITCH_LIM[1], ELBOW_LIM[1]])
        if self.lo is not None:
            idx = [7 * a + PITCH, 7 * a + ELBOW]
            lo = np.maximum(lo, self.lo[idx] + 0.05 - self.q0[idx])
            hi = np.minimum(hi, self.hi[idx] - 0.05 - self.q0[idx])
        return lo, hi

    def q14(self, off=None):
        off = self.off if off is None else off
        q = self.q0.copy()
        for a in range(2):
            q[7 * a + PITCH] += off[a, 0]
            q[7 * a + ELBOW] += off[a, 1]
        return q

    def step(self, rate, dt):
        """rate (2, 2) rad/s [arm][pitch, elbow]; returns the 14 arm joint targets."""
        rate = np.asarray(rate, np.float64).reshape(2, 2)
        prev = self.off.copy()
        for a in range(2):
            r = np.clip(rate[a], -self.v_out, self.v_out)
            if np.abs(r).max() > RATE_EPS:
                want = r
                self.clear[a] = 0.0
            else:
                self.clear[a] = self.clear[a] + dt
                want = np.zeros(2)
                if self.clear[a] > self.hold_s:
                    want = np.clip(-2.0 * self.off[a], -self.v_in, self.v_in)
            dv = np.clip(want - self.vel[a], -self.a_max * dt, self.a_max * dt)
            self.vel[a] += dv
            off = self.off[a] + self.vel[a] * dt
            lo, hi = self.limits(a)
            stop = (off < lo) | (off > hi)
            off = np.clip(off, lo, hi)
            drop = lambda o: abs(self.q0[7 * a + PITCH] + o[0] + self.q0[7 * a + ELBOW] + o[1])  # noqa: E731
            # Torque peaks with the forearm level. Block only a step that brings it back
            # toward level from a pose already clear of that peak. The debug pose starts
            # level, and both swing directions leave the peak, so they are allowed.
            if drop(np.zeros(2)) >= FOREARM_DROP_MIN and drop(off) < FOREARM_DROP_MIN and drop(off) < drop(self.off[a]):
                off = self.off[a].copy()
                stop[:] = True
            self.off[a] = off
            self.vel[a][stop] = 0.0
        if self.pose_ok is not None and not self.pose_ok(self.q14()):
            for a in range(2):                              # undo the arm that made it bad
                trial = self.off.copy()
                trial[a] = prev[a]
                if self.pose_ok(self.q14(trial)):
                    self.off = trial
                    self.vel[a] = 0.0
                    break
            else:
                self.off = prev
                self.vel[:] = 0.0
        return self.q14()


# -- the network's input and its numpy forward pass ------------------------------------

def arm_input(feat_stack, q14, qd14, off, a):
    """One arm's input vector. feat_stack (STACK, 2, N_CHIPS, N_FEAT), newest last;
    q14/qd14 measured; off (2, 2) the integrator's offsets; a 0 left, 1 right.
    The right arm is mirrored into the left's frame, so one network drives both.
    The left is the reference because its back-facing chips (forearm socket 0, upper
    arm socket 3) land on front-facing right sockets under the mirror, and mirroring
    the left would teach the network the wrong direction for them."""
    m = MIRROR_Q if a == 1 else np.ones(7)
    q = np.asarray(q14)[7 * a:7 * a + 7] * m
    qd = np.asarray(qd14)[7 * a:7 * a + 7] * m
    f = np.asarray(feat_stack)[:, a]
    if a == 1:
        f = f[:, MIRROR_CHIP]
    return np.concatenate([f.reshape(-1), q, 0.3 * qd, off[a]]).astype(np.float32)


def input_size():
    return STACK * N_CHIPS * N_FEAT + 7 + 7 + 2


class PushPolicy:
    """The trained MLP in numpy: arm_input -> push rate (pitch, elbow) in units of V_OUT."""

    def __init__(self, path):
        cfg = json.load(open(os.path.join(path, 'config.json'), encoding='utf-8'))
        w = np.load(os.path.join(path, 'policy.npz'))
        self.cfg = cfg
        self.mu, self.sd = w['mu'], w['sd']
        self.layers = [(w[f'W{i}'], w[f'b{i}']) for i in range(cfg['n_layers'])]
        self.v_out = np.asarray(cfg.get('v_out', V_OUT), np.float64)

    def __call__(self, x):
        h = (np.asarray(x, np.float32) - self.mu) / self.sd
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = h * (1.0 / (1.0 + np.exp(-h)))                # SiLU
        return np.tanh(h)


class PushRunner:
    """Filter + frame stack + network for both arms; rate() -> (2, 2) rad/s."""

    def __init__(self, policy):
        self.policy = policy
        self.filter = ChipFilter()
        self.stack = []

    def rate(self, readings, fresh, q14, qd14, off, t):
        self.filter.update(readings, fresh, t)
        f = self.filter.features(t)
        self.stack = (self.stack + [f])[-STACK:]
        while len(self.stack) < STACK:
            self.stack.insert(0, f)
        fs = np.stack(self.stack)
        x = np.stack([arm_input(fs, q14, qd14, off, a) for a in range(2)])
        r = self.policy(x) * self.policy.v_out
        r[1] *= MIRROR_Q[[PITCH, ELBOW]]          # back out of the mirrored frame
        return np.where(np.abs(r) < DEADBAND, 0.0, r)
