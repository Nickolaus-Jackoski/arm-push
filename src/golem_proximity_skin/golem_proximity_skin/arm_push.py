"""Arm push-away: the expert, the sim episodes and the data generator.

    python3 -m golem_proximity_skin.arm_push gen data/arm_push_v1 --episodes 2000
    python3 -m golem_proximity_skin.arm_push view --seed 3 [--policy DIR]   # MuJoCo viewer
    python3 -m golem_proximity_skin.arm_push video out.mp4 --seeds 1 2 3 [--policy DIR]

Something near an arm's skin pushes that arm away along the robot's forward axis:
a hand in front swings the arm back (shoulder pitch +), a hand behind swings it
forward, through shoulder pitch and elbow only, the closer the faster. Torso and
head chips are not used; each arm reacts to its own chips only.

The expert (ArmPushExpert) works from the skin's environment returns (self-view and
crosstalk removed by SkinEnvFilter) and the measured joints: per live chip the
nearest trusted return gives a point p in the pelvis frame and a weight
w = clip((D_FAR - d) / (D_FAR - D_NEAR), 0, 1). The arm's shoulder-pitch rate is
sign(u_x) * V_OUT * max(w), u the direction from p to the chip, so a return in front
swings the arm back and one behind swings it forward, at a speed set only by
distance. The elbow stays put. PushIntegrator (push_policy) does the rest, as it
does on the robot.

Episodes: the H1-2 starts in a random arm pose; one or two hands (sphere + forearm
capsule, skin reflectivity) approach an arm part from the front, back, diagonals or
side, stop short of it or touch it, hold still or keep following it, then leave;
others pass by or never come. The skin is the Nov sensor model; per episode a
random set of live sockets (half the time the real suit's), sometimes a stuck chip
(~20 zones at 1-12 mm) and board dropouts of 0.3-0.6 s.
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import get_context

import mujoco
import numpy as np
import pinocchio as pin
import yaml

from . import vl53l5cx
from .frame_ik import ENABLED_JOINTS, FrameTaskIK
from .person_react import DEFAULT_MJCF, DEFAULT_SENSOR_MODEL, PERSON_LOGIT, Q_NOISE, QD_NOISE, Scene
from .push_policy import (ARM_PARTS, ELBOW, ELBOW_FROM_PITCH, N_CHIPS, PITCH, SIDES, V_OUT, ChipFilter, PushIntegrator,
                          PushPolicy, PushRunner, arm_sockets)
from .torso_ik import TorsoFrameIK

HERE = os.path.dirname(os.path.abspath(__file__))
SUIT_LAYOUT = os.path.join(HERE, '..', 'config', 'h12_skin_suit.yaml')
SCHEMA = 1

D_FAR, D_NEAR = 0.40, 0.05      # m: a return starts to push / pushes fully
W_DECAY = 3.0                   # 1/s: how fast a chip's push weight fades once its return is gone
SELF_MIN = 0.015                # m sphere clearance the arms keep
CAL_FRAMES = 25

# The H1-2 with its hands down at its sides (measured 2026-11-24), ENABLED_JOINTS order.
HANDS_DOWN = np.array([-0.014, -0.027, -0.236, 1.323, 0.516, -0.153, 0.347,
                       -0.159, -0.021, 0.303, 1.386, 0.309, -0.059, -0.299])
# GOLEM's debug pose for the arms (avoid_sim.DEBUG_LEFT, both sides): every joint 0.
DEBUG_ARMS = np.zeros(14)
# Sockets with a working chip on the real suit as the skins driver reports them (layout index).
REAL_LIVE = {'left_shoulder': [0, 1, 2, 3], 'left_upper_arm': [0, 1, 3, 4], 'left_forearm': [0, 1, 2, 3],
             'right_shoulder': [0, 1, 2, 3], 'right_upper_arm': [0, 3, 4, 5], 'right_forearm': [0, 1, 2, 3]}

HAND_R, FORE_R, FORE_L = 0.045, 0.035, 0.26
HAND_RGBA = [0.93, 0.76, 0.63, 1.0]
PARTS = {'shoulder': 0.07, 'upper': 0.055, 'elbow': 0.05, 'forearm': 0.045, 'wrist': 0.045}
PART_P = {'shoulder': 0.15, 'upper': 0.25, 'elbow': 0.2, 'forearm': 0.25, 'wrist': 0.15}
DIRS = {'front': (1, 0, 0), 'back': (-1, 0, 0), 'front_out': (0.7, 0.7, 0), 'back_out': (-0.7, 0.7, 0),
        'front_up': (0.7, 0, 0.7), 'front_down': (0.7, 0, -0.7), 'back_up': (-0.7, 0, 0.7),
        'back_down': (-0.7, 0, -0.7), 'out': (0, 1, 0), 'down': (0, 0, -1)}
DIR_P = {'front': 0.22, 'back': 0.22, 'front_out': 0.1, 'back_out': 0.1, 'front_up': 0.06,
         'front_down': 0.08, 'back_up': 0.06, 'back_down': 0.06, 'out': 0.06, 'down': 0.04}


def arm_layout_path(out_dir):
    """The suit layout with only the arm skins, every socket populated (the episode picks
    which are live), written once into out_dir."""
    path = os.path.join(out_dir, 'layout_arms_all.yaml')
    doc = yaml.safe_load(open(SUIT_LAYOUT, encoding='utf-8'))
    arm = {f'{s}_{p}' for s in SIDES for p, _ in ARM_PARTS}
    skins = []
    for s in doc['skins']:
        if s['name'] not in arm:
            continue
        s = dict(s, enabled=True)
        s['sensors'] = [{k: v for k, v in sen.items() if k != 'enabled'} for sen in s['sensors']]
        skins.append(s)
    doc['skins'] = skins
    os.makedirs(out_dir, exist_ok=True)
    tmp = f'{path}.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    os.replace(tmp, path)
    return path


# -- the expert ----------------------------------------------------------------------

class ChipKinematics:
    """Chip poses and the x-row of each chip's point Jacobian over (pitch, elbow), pelvis frame."""

    def __init__(self, layout, ik=None):
        self.ik = ik or FrameTaskIK(collision=False)
        m = self.ik.model
        skins = {s.name: s for s in layout.skins}
        self.chips = []                       # per arm: [(frame id, xyz, R)]
        self.cols = []
        for side in SIDES:
            row = []
            for skin, i in arm_sockets(side):
                s = skins[skin]
                P = s.sensors_in_parent()[i]
                row.append((m.getFrameId(s.parent), P.xyz, P.R))
            self.chips.append(row)
            self.cols.append([m.joints[m.getJointId(f'{side}_{j}_joint')].idx_v
                              for j in ('shoulder_pitch', 'elbow')])

    def update(self, q14):
        """(origin (2, N, 3), R (2, N, 3, 3), jx (2, N, 2)) at q14."""
        m, d = self.ik.model, self.ik.data
        q = self.ik.to_model(q14)
        pin.computeJointJacobians(m, d, q)
        pin.updateFramePlacements(m, d)
        o = np.zeros((2, N_CHIPS, 3))
        R = np.zeros((2, N_CHIPS, 3, 3))
        jx = np.zeros((2, N_CHIPS, 2))
        cache = {}
        for a in range(2):
            for c, (fid, xyz, Rp) in enumerate(self.chips[a]):
                T = d.oMf[fid]
                if fid not in cache:
                    cache[fid] = pin.getFrameJacobian(m, d, fid, pin.LOCAL_WORLD_ALIGNED)
                J = cache[fid]
                p = T.translation + T.rotation @ xyz
                o[a, c], R[a, c] = p, T.rotation @ Rp
                r = p - T.translation
                Jp = J[:3] - pin.skew(r) @ J[3:]
                jx[a, c] = Jp[0, self.cols[a]]
        return o, R, jx


class ArmPushExpert:
    """Push rates (2 arms, [pitch, elbow]) from environment returns; see the module doc."""

    def __init__(self, kin):
        self.kin = kin
        self.reset()

    def reset(self):
        self.filter = ChipFilter()
        self.w = np.zeros((2, N_CHIPS))
        self.u = np.zeros((2, N_CHIPS, 3))

    def step(self, env, fresh, q14, t, dt):
        """env (2, N_CHIPS, 64) mm environment returns, fresh (2, N_CHIPS) new frames.

        The rate depends only on distance: a return at D_NEAR pushes at full speed, one at
        D_FAR barely moves, and the direction is away from the point along the body's x.
        No closing-speed term, so a flickering return cannot jerk the arm."""
        f = self.filter
        f.update(env, fresh, t)
        o, R, _ = self.kin.update(q14)
        ok = f.trusted() & ((t - f.t_frame) < 0.5)[..., None]
        big = np.where(ok, f.r.astype(np.float64), np.inf)
        k = big.argmin(-1)
        d = np.take_along_axis(big, k[..., None], -1)[..., 0] / 1000.0
        has = np.isfinite(d)
        lat = f.latched & ~has
        rays = vl53l5cx.ZONE_RAYS[k]                                   # (2, N, 3) sensor frame
        p = o + np.einsum('acij,acj->aci', R, rays * np.where(has, d, 0.0)[..., None])
        u = np.where(has[..., None], o - p, R[..., :, 2])              # away from the point
        u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-9
        d_eff = np.where(lat, 0.02, np.where(has, d, np.inf))
        w = np.clip((D_FAR - d_eff) / (D_FAR - D_NEAR), 0.0, 1.0)
        w[~np.isfinite(d_eff)] = 0.0
        # a near return flickers (half a hand's zones drop out per frame): fade, don't drop
        keep = self.w - W_DECAY * dt
        u = np.where((w < keep)[..., None], self.u, u)
        w = np.maximum(w, keep)
        self.w, self.u = w, u
        rate = np.zeros((2, 2))
        for a in range(2):
            on = w[a] > 0
            if not on.any():
                continue
            ux = float(np.average(u[a, on, 0], weights=w[a, on]))
            # +pitch swings the arm back (-x). u points from the return toward the chip,
            # so a return in front has u_x < 0 and the arm must pitch positive to leave it.
            rate[a, 0] = -float(np.sign(ux)) * V_OUT[0] * w[a].max()
            rate[a, 1] = float(np.clip(rate[a, 0] * ELBOW_FROM_PITCH, -V_OUT[1], V_OUT[1]))
        return rate


# -- the probe hands ---------------------------------------------------------------------

def add_probes(spec, n=2):
    for i in range(n):
        b = spec.worldbody.add_body(name=f'probe_hand_{i}', mocap=True, pos=[6.0, 6.0 + i, -2.0])
        b.add_geom(name=f'probe_hand_{i}_g', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HAND_R, 0, 0],
                   rgba=HAND_RGBA, contype=0, conaffinity=0)
        b = spec.worldbody.add_body(name=f'probe_fore_{i}', mocap=True, pos=[6.0, 7.0 + i, -2.0])
        b.add_geom(name=f'probe_fore_{i}_g', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                   size=[FORE_R, FORE_L / 2.0, 0], rgba=HAND_RGBA, contype=0, conaffinity=0)


def _min_jerk(u):
    u = min(max(float(u), 0.0), 1.0)
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def _pick(rng, probs):
    keys = list(probs)
    p = np.array([probs[k] for k in keys], np.float64)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def plan_probe(rng, duration, side=None, kind=None):
    side = side or SIDES[rng.integers(2)]
    kind = kind or _pick(rng, {'touch': 0.7, 'pass': 0.2, 'none': 0.1})
    name = _pick(rng, DIR_P)
    out = 1.0 if side == 'left' else -1.0
    d = np.array(DIRS[name], np.float64) * np.array([1.0, out, 1.0])
    jit = rng.normal(0.0, 0.2, 3)
    d = _unit(d + jit)
    contact = rng.random() < 0.4
    p = dict(kind=kind, side=side, part='chip' if rng.random() < 0.5 else _pick(rng, PART_P),
             chip=None, chip_u=float(rng.random()), dir_name=name, dir=d,
             gap=float(rng.uniform(-0.01, 0.02) if contact else rng.uniform(0.03, 0.20)),
             d_start=float(rng.uniform(0.45, 0.85)), t0=float(rng.uniform(0.3, 2.0)),
             t_app=float(rng.uniform(0.6, 2.2)), t_hold=float(rng.uniform(0.5, 2.5)),
             t_ret=float(rng.uniform(0.6, 1.5)), follow=bool(rng.random() < 0.5),
             pass_gap=float(rng.uniform(0.30, 0.60)), pass_s=float(rng.uniform(1.5, 3.0)),
             tilt=_unit(d + np.array([0.0, 0.0, -0.5]) + rng.normal(0.0, 0.25, 3)))
    if kind == 'pass':
        tang = _unit(np.cross(d, rng.normal(0.0, 1.0, 3)))
        p['tang'] = tang
    if p['t0'] + p['t_app'] + p['t_hold'] + p['t_ret'] > duration:
        p['t_hold'] = max(0.3, duration - p['t0'] - p['t_app'] - p['t_ret'])
    return p


class Probes:
    def __init__(self, model, n=2):
        self.n = n
        self.mocap = [(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'probe_hand_{i}')],
                       model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'probe_fore_{i}')])
                      for i in range(n)]
        self.geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'probe_{k}_{i}_g')
                               for i in range(n) for k in ('hand', 'fore')])
        self.body = {}
        for side in SIDES:
            for b in ('shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_yaw'):
                self.body[f'{side}_{b}'] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                                             f'{side}_{b}_link')
        self.arm_geoms = {}
        for side in SIDES:
            ids = [self.body[f'{side}_{b}'] for b in ('shoulder_roll', 'shoulder_yaw', 'elbow',
                                                     'wrist_roll', 'wrist_yaw')]
            self.arm_geoms[side] = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in ids
                                             and model.geom_group[g] in (0, 1, 3)])
        self.plans = [None] * n
        self.anchor = [None] * n
        self.hand = [None] * n
        self.chip_pose = None       # (side index, chip) -> (world position, normal), set by PushSim

    def park(self, data, i):
        h, f = self.mocap[i]
        data.mocap_pos[h] = [6.0 + i, 6.0, -2.0]
        data.mocap_pos[f] = [6.0 + i, 7.0, -2.0]
        self.hand[i] = None

    def part_point(self, data, side, part, chip=None):
        x = lambda b: data.xpos[self.body[f'{side}_{b}']]      # noqa: E731
        if part == 'chip':
            return self.chip_pose(SIDES.index(side), chip)[0]
        if part == 'shoulder':
            return x('shoulder_roll').copy()
        if part == 'upper':
            return 0.5 * (x('shoulder_roll') + x('elbow'))
        if part == 'elbow':
            return x('elbow').copy()
        if part == 'forearm':
            return 0.5 * (x('elbow') + x('wrist_roll'))
        return x('wrist_roll').copy()

    def _place(self, data, i, hand, tilt):
        h, f = self.mocap[i]
        data.mocap_pos[h] = hand
        data.mocap_pos[f] = hand + tilt * (HAND_R + FORE_L / 2.0)
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, tilt)
        data.mocap_quat[f] = q
        self.hand[i] = hand

    def move(self, data, t, dt):
        for i, p in enumerate(self.plans):
            if p is None or p['kind'] == 'none' or t < p['t0']:
                self.park(data, i)
                continue
            if self.anchor[i] is None:
                self.anchor[i] = self.part_point(data, p['side'], p['part'], p['chip'])
                if p['part'] == 'chip':
                    # toward the chip from the side it faces, leaning front or back
                    n = self.chip_pose(SIDES.index(p['side']), p['chip'])[1]
                    lean = np.sign(n[0]) if abs(n[0]) > 0.15 else np.sign(p['dir'][0])
                    p['dir'] = _unit(n + np.array([0.6 * lean, 0.0, 0.0]) + 0.3 * (p['dir'] - p['dir'] @ n * n))
                    p['tilt'] = _unit(p['dir'] + np.array([0.0, 0.0, -0.5]))
            a0 = self.anchor[i]
            R = PARTS.get(p['part'], 0.0) + HAND_R
            d = p['dir']
            tau = t - p['t0']
            if p['kind'] == 'pass':
                u = tau / p['pass_s']
                if u > 1.0:
                    self.park(data, i)
                    continue
                hand = a0 + d * (R + p['pass_gap']) + p['tang'] * 0.7 * (2.0 * _min_jerk(u) - 1.0)
            elif tau < p['t_app']:
                s = _min_jerk(tau / p['t_app'])
                hand = a0 + d * (R + p['gap'] + (p['d_start'] - p['gap']) * (1.0 - s))
            elif tau < p['t_app'] + p['t_hold']:
                if p['follow']:
                    want = self.part_point(data, p['side'], p['part'], p['chip']) + d * (R + p['gap'])
                    prev = self.hand[i] if self.hand[i] is not None else want
                    step = want - prev
                    n = np.linalg.norm(step)
                    hand = prev + (step * min(1.0, 0.30 * dt / n) if n > 1e-9 else 0.0)
                else:
                    hand = a0 + d * (R + p['gap'])
            elif tau < p['t_app'] + p['t_hold'] + p['t_ret']:
                if 'leave_from' not in p:
                    p['leave_from'] = self.hand[i].copy()
                s = _min_jerk((tau - p['t_app'] - p['t_hold']) / p['t_ret'])
                hand = p['leave_from'] + d * (p['d_start'] - p['gap']) * s
            else:
                self.park(data, i)
                continue
            self._place(data, i, hand, p['tilt'])

    def clearance(self, model, data, side, distmax=1.0):
        best = distmax
        ft = np.zeros(6)
        for i in range(self.n):
            if self.hand[i] is None:
                continue
            for pg in self.geoms[2 * i:2 * i + 2]:
                for rg in self.arm_geoms[side]:
                    best = min(best, mujoco.mj_geomDistance(model, data, int(pg), int(rg), best, ft))
        return float(best)


# -- an episode --------------------------------------------------------------------------

def sample_start(rng, sph_ik):
    """The debug pose (GOLEM home: every arm joint 0, forearms level) with +-0.03 rad jitter."""
    for _ in range(200):
        q = DEBUG_ARMS + rng.uniform(-0.03, 0.03, 14)
        if sph_ik.self_clearance(np.concatenate([[0.0], q])) > SELF_MIN + 0.01:
            return q
    return DEBUG_ARMS.copy()


def sample_live(rng):
    """(2, N_CHIPS) bool: half the episodes the real suit's sockets, else random ones."""
    live = np.zeros((2, N_CHIPS), bool)
    real = rng.random() < 0.5
    for a, side in enumerate(SIDES):
        for c, (skin, i) in enumerate(arm_sockets(side)):
            live[a, c] = i in REAL_LIVE[skin] if real else False
        if not real:
            base = 0
            for part, n in ARM_PARTS:
                k = int(rng.integers(2, n + 1))
                live[a, base + rng.choice(n, k, replace=False)] = True
                base += n
    return live


class PushSim:
    """Scene + probes + the expert, reused across episodes in one process."""

    def __init__(self, layout_path, sensor_model=DEFAULT_SENSOR_MODEL, mjcf=DEFAULT_MJCF, seed=0):
        self.scene = Scene(mjcf=mjcf, layout_path=layout_path, sensor_model_path=sensor_model, seed=seed,
                           extra_spec=add_probes)
        sc = self.scene
        self.probes = Probes(sc.model)
        self.kin = ChipKinematics(sc.layout)
        self.sph = TorsoFrameIK(collision=False)
        self.expert = ArmPushExpert(self.kin)
        rows = {n: r for r, n in enumerate(sc.sensor_names)}
        self.rows = np.array([[rows[f'{skin}_sensor_{i}'] for skin, i in arm_sockets(side)] for side in SIDES])
        skin_k = {s.name: k for k, s in enumerate(sc.layout.skins)}
        self.chip_src = [[(skin_k[skin], i) for skin, i in arm_sockets(side)] for side in SIDES]
        self.probes.chip_pose = self.chip_pose

    def chip_pose(self, a, c):
        """World position and boresight of arm a's chip c now."""
        k, i = self.chip_src[a][c]
        bid, sensors = self.scene.caster._sensors[k]
        d = self.scene.data
        R = d.xmat[bid].reshape(3, 3)
        xyz, Rs = sensors[i]
        return d.xpos[bid] + R @ xyz, R @ Rs[:, 2]

    def pose_ok(self, q14):
        return self.sph.self_clearance(np.concatenate([[0.0], q14])) > SELF_MIN

    def arm(self, pack):
        return pack[self.rows]

    def run(self, seed, cfg, runner=None, render=None, record=True):
        sc, m, d = self.scene, self.scene.model, self.scene.data
        rng = np.random.default_rng(seed)
        duration = float(cfg.get('duration', 8.0))
        nb = len(sc.layout.skins)
        skin_dt = 1.0 / sc.layout.rate_hz
        dt = m.opt.timestep
        n_ctrl = max(1, int(round(1.0 / sc.ctrl_hz / dt)))
        T = int(math.floor(duration / skin_dt))
        q0 = cfg['q0'] if 'q0' in cfg else sample_start(rng, self.sph)
        live = cfg['live'] if 'live' in cfg else sample_live(rng)
        if 'probes' in cfg:
            plans = cfg['probes']
        else:
            first = plan_probe(rng, duration)
            second = None
            if rng.random() < 0.25:
                other = first['side'] if rng.random() < 0.3 else SIDES[1 - SIDES.index(first['side'])]
                second = plan_probe(rng, duration, side=other, kind=_pick(rng, {'touch': 0.7, 'pass': 0.3}))
            plans = [first, second]
        sc.randomize(np.random.default_rng(seed + 7919))
        gl = sc.caster.geom_logit
        skin_logit = float(rng.uniform(*PERSON_LOGIT['skin']))
        for g in self.probes.geoms:
            gl[g] = skin_logit
        sc.reset(q0)
        plans = [None if p is None else dict(p) for p in plans]
        for p in plans:
            if p is not None and p['part'] == 'chip' and p['chip'] is None:
                on = np.flatnonzero(live[SIDES.index(p['side'])])
                if len(on):
                    p['chip'] = int(on[min(int(p['chip_u'] * len(on)), len(on) - 1)])
                else:
                    p['part'] = 'forearm'
        self.probes.plans = plans
        self.probes.anchor = [None, None]
        for i in range(2):
            self.probes.park(d, i)
        mujoco.mj_forward(m, d)
        obs = np.random.default_rng(seed + 104729)
        # a stuck chip: ~20 zones at 1-12 mm the whole episode
        stuck = np.zeros((2, N_CHIPS, 64), np.uint16)
        if cfg.get('stuck', rng.random() < 0.25):
            on = np.argwhere(live)
            a, c = on[rng.integers(len(on))]
            z = rng.choice(64, int(rng.integers(12, 28)), replace=False)
            stuck[a, c, z] = rng.integers(1, 13, len(z))
        # board dropouts: no new frame from one skin for 0.3-0.6 s
        drops = []
        if cfg.get('dropouts', rng.random() < 0.3):
            for _ in range(int(rng.integers(1, 4))):
                t0 = float(rng.uniform(0.5, duration - 0.6))
                drops.append((int(rng.integers(2)), int(rng.integers(len(ARM_PARTS))), t0,
                              t0 + float(rng.uniform(0.3, 0.6))))
        part_of = np.concatenate([[k] * n for k, (_, n) in enumerate(ARM_PARTS)])

        def capture():
            frames = [sc.caster.cast_skin(d, k) for k in range(nb)]
            pack = np.concatenate([f[0] for f in frames], 0)
            q_cap = sc.ctrl.arms_q(d) + obs.normal(0.0, Q_NOISE, 14)
            missed = np.concatenate([sc.caster._missed[s.name] for s in sc.layout.skins])
            for k in range(nb):
                sc.env_filter.update_skin(k, q_cap, fresh=~sc.caster._missed[sc.layout.skins[k].name],
                                          base_qpos=d.qpos)
            return pack, ~missed

        sc.env_filter.reset()
        self.expert.reset()
        integ = PushIntegrator(q0, self.kin.ik.lo, self.kin.ik.hi, pose_ok=self.pose_ok)
        cal = np.zeros((CAL_FRAMES, 2, N_CHIPS, 64), np.uint16)
        for j in range(CAL_FRAMES):
            pack, _ = capture()
            sc.env_filter.calibrate(pack)
            cal[j] = np.where(live[..., None], np.maximum(self.arm(pack), stuck), 0)
        if runner is not None:
            runner.filter.reset()
            runner.stack = []
            for j in range(CAL_FRAMES):
                runner.filter.calibrate(cal[j])
        rec = {k: np.zeros(s, t) for k, s, t in (
            ('t', T, np.float32), ('readings', (T, 2, N_CHIPS, 64), np.uint16),
            ('fresh', (T, 2, N_CHIPS), bool), ('q', (T, 14), np.float32), ('qd', (T, 14), np.float32),
            ('off', (T, 2, 2), np.float32), ('rate_expert', (T, 2, 2), np.float32),
            ('rate_cmd', (T, 2, 2), np.float32), ('q_cmd', (T, 14), np.float32),
            ('w', (T, 2, N_CHIPS), np.float32), ('clear', (T, 2), np.float32))}
        step = 0
        q_cmd = q0.copy()
        pack, fresh_all = capture()
        for f in range(T):
            t = f * skin_dt
            arm_r = self.arm(pack)
            fresh = self.arm(fresh_all) & live
            for a, part, t0, t1 in drops:
                if t0 <= t < t1:
                    fresh[a, part_of == part] = False
            readings = np.where(live[..., None], np.maximum(arm_r, stuck), 0).astype(np.uint16)
            env = np.where(live[..., None], self.arm(sc.env_filter.env(pack)), 0)
            env = np.where(stuck > 0, 0, env).astype(np.uint16)
            q_now = sc.ctrl.arms_q(d) + obs.normal(0.0, Q_NOISE, 14)
            qd_now = sc.ctrl.arms_qd(d) + obs.normal(0.0, QD_NOISE, 14)
            r_exp = self.expert.step(env, fresh, q_now, t, skin_dt)
            off_before = integ.off.copy()
            if runner is not None:
                r_cmd = runner.rate(readings, fresh, q_now, qd_now, off_before, t)
            else:
                r_cmd = r_exp
            q_cmd = integ.step(r_cmd, skin_dt)
            if record:
                rec['t'][f] = t
                rec['readings'][f], rec['fresh'][f] = readings, fresh
                rec['q'][f], rec['qd'][f] = q_now, qd_now
                rec['off'][f], rec['rate_expert'][f], rec['rate_cmd'][f] = off_before, r_exp, r_cmd
                rec['q_cmd'][f], rec['w'][f] = q_cmd, self.expert.w
                rec['clear'][f] = [self.probes.clearance(m, d, s) for s in SIDES]
            if render is not None:
                render(self, t, q_cmd, r_exp, r_cmd)
            sc.ctrl.set_arms(q_cmd)
            t_next = (f + 1) * skin_dt
            while d.time < t_next - 1e-9:
                if step % n_ctrl == 0:
                    self.probes.move(d, d.time, n_ctrl * dt)
                sc.ctrl.apply(d)
                mujoco.mj_step(m, d)
                step += 1
            mujoco.mj_kinematics(m, d)
            pack, fresh_all = capture()
        plans_json = [None if p is None else {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                              for k, v in p.items()} for p in plans]
        meta = {'seed': int(seed), 'frames': T, 'probes': plans_json,
                'max_off': np.abs(rec['off']).max(axis=(0, 2)).tolist(),
                'min_clear': rec['clear'].min(0).tolist(),
                'stuck': bool(stuck.any()), 'drops': len(drops)}
        arrays = dict(rec, cal=cal, live=live, q0=q0.astype(np.float32), seed=np.array(seed),
                      schema=np.array(SCHEMA), dt=np.array(skin_dt, np.float32))
        return arrays, meta


# -- generation -------------------------------------------------------------------------

_SIM = None


def _worker_init(layout_path, policy_dir):
    global _SIM, _RUNNER
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _SIM = PushSim(layout_path)
    _RUNNER = PushRunner(PushPolicy(policy_dir)) if policy_dir else None


_RUNNER = None


def _worker(job):
    seed, out_dir, cfg = job
    path = os.path.join(out_dir, f'episode_{seed:07d}.npz')
    if os.path.exists(path):
        return seed, None
    arrays, meta = _SIM.run(seed, cfg, runner=_RUNNER)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return seed, meta


def generate(out_dir, episodes, first_seed=0, workers=None, policy_dir=None, cfg=None):
    os.makedirs(out_dir, exist_ok=True)
    layout_path = arm_layout_path(out_dir)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(s, out_dir, dict(cfg or {})) for s in range(first_seed, first_seed + episodes)]
    metas = {}
    t0 = time.time()
    with get_context('spawn').Pool(workers, initializer=_worker_init, initargs=(layout_path, policy_dir)) as pool:
        for n, (seed, meta) in enumerate(pool.imap_unordered(_worker, jobs), 1):
            if meta is not None:
                metas[seed] = meta
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)}  {el:.0f} s, {el / n * (len(jobs) - n):.0f} s left', flush=True)
    index = os.path.join(out_dir, 'dataset.json')
    old = json.load(open(index)) if os.path.exists(index) else {'episodes': {}}
    old['episodes'].update({str(k): v for k, v in metas.items()})
    old.update(schema=SCHEMA, policy=policy_dir, layout=layout_path)
    with open(index, 'w') as f:
        json.dump(old, f)
    return metas


# -- viewing -----------------------------------------------------------------------------

def demo_probes(side, direction, part='forearm', gap=0.01, follow=False, chip=None):
    out = 1.0 if side == 'left' else -1.0
    d = _unit(np.array(DIRS[direction], np.float64) * np.array([1.0, out, 1.0]))
    return dict(kind='touch', side=side, part=part, chip=chip, chip_u=0.0, dir_name=direction, dir=d, gap=gap,
                d_start=0.6, t0=0.8, t_app=1.5, t_hold=2.0, t_ret=1.0, follow=follow, pass_gap=0.4, pass_s=2.0,
                tilt=_unit(d + np.array([0.0, 0.0, -0.5])))


# (side, direction, part, chip): chips are feature indices (shoulder 0-5, upper arm 6-11, forearm 12-19)
DEMO = [('right', 'front', 'chip', 13), ('right', 'back', 'chip', 9), ('left', 'front', 'upper', None),
        ('left', 'back', 'upper', None), ('right', 'front', 'shoulder', None), ('left', 'back', 'chip', 10),
        ('left', 'front', 'chip', 6), ('right', 'back', 'forearm', None)]


def real_live():
    live = np.zeros((2, N_CHIPS), bool)
    for a, s in enumerate(SIDES):
        for c, (skin, i) in enumerate(arm_sockets(s)):
            live[a, c] = i in REAL_LIVE[skin]
    return live


def demo_cfg(k):
    side, direction, part, chip = DEMO[k % len(DEMO)]
    what = f'{side} {part}' + (f' {arm_sockets(side)[chip][0]} socket {arm_sockets(side)[chip][1]}' if chip is not None else '')
    return dict(q0=HANDS_DOWN.copy(), live=real_live(), stuck=False, dropouts=False, duration=6.5,
                probes=[demo_probes(side, direction, part, follow=True, chip=chip), None]), \
        f'{what}, hand from the {direction}'


def view(seed, policy_dir=None, demo=None, realtime=True):
    import mujoco.viewer
    sim = PushSim(arm_layout_path(os.path.join(os.path.expanduser('~'), '.cache', 'arm_push')))
    runner = PushRunner(PushPolicy(policy_dir)) if policy_dir else None
    with mujoco.viewer.launch_passive(sim.scene.model, sim.scene.data) as v:
        k = 0
        while v.is_running():
            if demo:
                cfg, label = demo_cfg(k)
            else:
                cfg, label = {}, f'seed {seed + k}'
            print(f'[arm_push] {label}', flush=True)
            last = [time.monotonic()]

            def render(s, t, q_cmd, r_exp, r_cmd):
                v.sync()
                if realtime:
                    dt = 1.0 / s.scene.layout.rate_hz - (time.monotonic() - last[0])
                    if dt > 0:
                        time.sleep(dt)
                last[0] = time.monotonic()
                if not v.is_running():
                    raise KeyboardInterrupt
            try:
                sim.run(seed + k, cfg, runner=runner, render=render, record=False)
            except KeyboardInterrupt:
                break
            k += 1


def video(out, seeds, policy_dir=None, demo=False, width=960, height=720):
    from .simulate import VideoWriter
    sim = PushSim(arm_layout_path(os.path.join(os.path.expanduser('~'), '.cache', 'arm_push')))
    runner = PushRunner(PushPolicy(policy_dir)) if policy_dir else None
    m = sim.scene.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(width, m.vis.global_.offwidth), max(height, m.vis.global_.offheight)
    r = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 1.05]
    cam.distance, cam.azimuth, cam.elevation = 2.3, 140.0, -12.0
    fps = sim.scene.layout.rate_hz
    w = VideoWriter(out, fps)
    for k, s in enumerate(seeds):
        cfg, label = demo_cfg(s) if demo else ({}, f'seed {s}')
        print(f'[arm_push] {label}', flush=True)

        def render(sim_, t, q_cmd, r_exp, r_cmd):
            r.update_scene(sim_.scene.data, cam)
            w.add(r.render())
        sim.run(s, cfg, runner=runner, render=render, record=False)
    w.close()
    print(f'[arm_push] wrote {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen')
    g.add_argument('out')
    g.add_argument('--episodes', type=int, default=2000)
    g.add_argument('--first-seed', type=int, default=0)
    g.add_argument('--workers', type=int, default=0)
    g.add_argument('--policy', default='', help='DAgger: this policy drives, the expert labels')
    vw = sub.add_parser('view')
    vw.add_argument('--seed', type=int, default=0)
    vw.add_argument('--policy', default='')
    vw.add_argument('--demo', action='store_true', help='scripted front/back touches on each arm')
    vd = sub.add_parser('video')
    vd.add_argument('out')
    vd.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    vd.add_argument('--policy', default='')
    vd.add_argument('--demo', action='store_true')
    args = ap.parse_args(argv)
    if args.cmd == 'gen':
        generate(args.out, args.episodes, args.first_seed, args.workers or None, args.policy or None)
    elif args.cmd == 'view':
        view(args.seed, args.policy or None, demo=args.demo)
    else:
        video(args.out, args.seeds, args.policy or None, demo=args.demo)
    return 0


if __name__ == '__main__':
    sys.exit(main())
