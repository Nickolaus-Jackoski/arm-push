"""Run the arm push-away policy on the real H1-2, or dry-run it.

Something near the front of an arm's skin swings that arm back, something behind
it swings it forward, through shoulder pitch and elbow only, faster the closer it
is. Once nothing is near, the arm holds for a moment and returns slowly to where it
started. Each arm reacts to its own chips only; torso and head chips are not used.
The torso yaw is held. On the real robot that is the angle measured at the
start, and the command never leaves it. In --sim the hold is 0.

Dry-run (default) reads ``/skin/*/tof`` and ``/joint_states`` and prints what it
would command; it publishes nothing. Motors-on publishes ``/safety/lowcmd_upper_in``
only, on ROS domain 0, after you type ENABLE. ``--sim`` previews against the
GOLEM sim (a domain with /clock) and adds the debug leg stance on
``/safety/lowcmd_lower_in``. The robot starts wherever it is (hands down is fine);
keep everyone clear for the first 2 s while the skin calibrates.

Stop ``frame_task_server`` first or it will fight this node on the safety input.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from golem_skins.smooth_real import LEFT, RIGHT, TORSO, _clock_present, _domain, _joints, _policy_src

CAL_S = 2.0
# The network was trained at 12.5 Hz, so its frame stack stays on that clock.
# The motor command is published much faster: at 12.5 Hz a 1 rad/s slew is an
# 0.08 rad step, and the shoulder kp of 100 turns that step into an 8 Nm yank.
POLICY_HZ = 12.5
CMD_HZ = 100.0
# Command speed cap, torso + left arm + right arm, rad/s.
# relax_safety_split estops the shoulder pitch at 9 rad/s and the elbow at 20.
# 0.70 and 0.40 stay under a tenth of those. The 0.18 rad lead clip keeps the
# shoulder position torque at or under 18 Nm (kp 100) against a 40 Nm estop.
_ARM_RAMP = np.array([0.70, 0.25, 0.25, 0.40, 0.25, 0.25, 0.25])
# Network pitch output tops out near 0.45 rad/s. Scale it only up to the cap
# above. After the pole is gone the integrator returns pitch and elbow to the
# pose measured at start, the debug pose when they begin there.
RATE_SCALE = np.array([1.56, 1.0])
# Torso yaw is held at 0. The models do not command it.
RAMP_V = np.concatenate([[0.30], _ARM_RAMP, _ARM_RAMP])
# Acceleration of the published command, same joint order as RAMP_V.
# Shoulder pitch takes about half a second to reach 0.70 rad/s and the same
# to stop, so the swing is one ease-in and one ease-out.
_A_CMD = np.concatenate([[0.8], np.array([1.40, 0.5, 0.5, 0.5, 0.4, 0.4, 0.4]),
                         np.array([1.40, 0.5, 0.5, 0.5, 0.4, 0.4, 0.4])])
_TAU_RATE = 0.25  # s: smooths how hard the push is
_COMMIT_DEAD = 0.08   # rad/s: quieter than this does not pick a direction
_COMMIT_FLIP_S = 0.70  # s: an opposite reading has to hold this long to reverse
# A return farther than this is the room, not a touch. The network still
# emits a swing from those, and committing that sign runs the arm to the stop.
_ACT_MM = 400.0


def _commit_rate(rate, prev, commit, oppose_s, off, dt):
    """Keep each arm's pitch direction until the opposite reading holds.

    A close pole flickers between front and back chips. Reversing on each
    flicker is the jerk. A quiet reading is left alone so the arm can return.
    """
    out = np.array(rate, np.float64, copy=True)
    commit = np.array(commit, np.float64, copy=True)
    oppose_s = np.array(oppose_s, np.float64, copy=True)
    for a in range(2):
        s = float(rate[a, 0])
        if abs(s) < _COMMIT_DEAD:
            oppose_s[a] = 0.0
            if abs(off[a, 0]) < 0.05:
                commit[a] = 0.0
            continue
        sign = 1.0 if s > 0.0 else -1.0
        if commit[a] == 0.0 or sign == commit[a]:
            commit[a] = sign
            oppose_s[a] = 0.0
        else:
            oppose_s[a] += dt
            if oppose_s[a] < _COMMIT_FLIP_S:
                out[a, 0] = commit[a] * max(abs(float(prev[a, 0])), _COMMIT_DEAD)
            else:
                commit[a] = sign
                oppose_s[a] = 0.0
        if out[a, 1] * commit[a] < 0.0:
            out[a, 1] = 0.0
    return out, commit, oppose_s


def _shape_cmd(sent, vel, goal, measured, dt, ramp, a_max, margin):
    """Ease sent toward goal. Speed and acceleration stay capped, and the speed
    drops early enough to stop on the goal. Past the lead limit the extra
    velocity is dropped so a sagging joint is not given the arm's falling
    speed. The position stays within margin of the measured joints, which
    keeps the safety torque limit."""
    err = goal - sent
    v_stop = np.sqrt(np.maximum(2.0 * a_max * np.abs(err), 0.0))
    v_des = np.sign(err) * np.minimum(ramp, v_stop)
    vel = vel + np.clip(v_des - vel, -a_max * dt, a_max * dt)
    vel = np.clip(vel, -ramp, ramp)
    raw = sent + vel * dt
    lo = measured - margin
    hi = measured + margin
    sent = np.clip(raw, lo, hi)
    vel = np.where(raw > hi, np.minimum(vel, 0.0), vel)
    vel = np.where(raw < lo, np.maximum(vel, 0.0), vel)
    vel = np.clip(vel, -ramp, ramp)
    return sent, vel


def _weights() -> str:
    env = os.environ.get('GOLEM_ARM_PUSH_POLICY', '').strip()
    if env:
        return env
    return os.path.expanduser('~/GOLEM-skins/policies/arm_push_v1')


def _confirm() -> bool:
    sys.stderr.write(
        '\nThis publishes BOTH arms and the torso on /safety/lowcmd_upper_in.\n'
        'Stop frame_task_server first. E-stop in hand. The torso yaw stays where\n'
        'it is. The arms will move when something comes near their skin.\n'
        'Start from the debug pose (arms out, forearms level). Keep clear for\n'
        'the first 2 s.\n'
        'Type ENABLE to continue: ')
    sys.stderr.flush()
    return sys.stdin.readline().strip() == 'ENABLE'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--enable-motors', action='store_true',
                    help='publish /safety/lowcmd_upper_in (real robot, domain 0 only)')
    ap.add_argument('--sim', action='store_true',
                    help='preview in the GOLEM sim (sim domain with /clock only): same arm '
                         'command as --enable-motors, plus the debug leg stance on '
                         '/safety/lowcmd_lower_in')
    ap.add_argument('--yes', action='store_true', help='skip the ENABLE prompt')
    ap.add_argument('--policy', default='')
    ap.add_argument('--arms', choices=('both', 'left', 'right'), default='both',
                    help='which arms may move (the other holds its start pose)')
    ap.add_argument('--sim-touch', action='append', default=[], metavar='SKIN/SOCKET@START',
                    help='--sim only: a scripted hand on one chip, e.g. right_upper_arm/0@4 '
                         '(closes 250 -> 30 mm from START s, holds 2 s, leaves); repeatable')
    ap.add_argument('--low-cmd', default='/safety/lowcmd_upper_in')
    ap.add_argument('--rate', type=float, default=POLICY_HZ,
                    help='policy Hz. The motor command is always published at 100 Hz.')
    ap.add_argument('--joint-states', default='/joint_states')
    ap.add_argument('--joint-timeout', type=float, default=0.5)
    args = ap.parse_args(argv)

    domain = _domain()
    if args.enable_motors and domain != 0:
        print(f'arm_push_real: refusing motors on ROS_DOMAIN_ID={domain}. '
              'The real robot is domain 0. This was a dry-run check only.', file=sys.stderr)
        return 2
    if args.sim_touch and not args.sim:
        print('arm_push_real: --sim-touch is for --sim only', file=sys.stderr)
        return 2
    if args.sim and (args.enable_motors or domain <= 0):
        print(f'arm_push_real: --sim needs a sim domain (not 0) and no --enable-motors; '
              f'ROS_DOMAIN_ID={domain}', file=sys.stderr)
        return 2

    src = _policy_src()
    if src not in sys.path:
        sys.path.insert(0, src)
    from golem_proximity_skin.avoid_robot import LEFT_SLOTS, RIGHT_SLOTS, TORSO_SLOT, fill_lowcmd
    from golem_skins.avoid_sim import (
        DEBUG_LEGS, LEGS, _LEG_MARGIN, _UPPER_MARGIN, _cap_upper_gains, _fill_lower, _slew)
    from golem_proximity_skin.frame_ik import FrameTaskIK
    from golem_proximity_skin.layout import load_layout
    from golem_proximity_skin.listener import SensorListener
    from golem_proximity_skin.push_policy import (
        N_CHIPS, SIDES, PushIntegrator, PushPolicy, PushRunner, arm_sockets)
    from golem_proximity_skin.torso_ik import TorsoFrameIK

    path = args.policy or _weights()
    cfg_path = os.path.join(path, 'config.json')
    kind = ''
    if os.path.isfile(cfg_path):
        kind = json.load(open(cfg_path, encoding='utf-8')).get('kind') or ''
    if kind in ('act', 'flow'):
        if not os.path.isfile(os.path.join(path, 'model.pt')):
            print(f'arm_push_real: missing weights at {path}', file=sys.stderr)
            return 1
        from golem_proximity_skin.push_alt import PushAlt
        policy = PushAlt(path)
    else:
        if not os.path.isfile(os.path.join(path, 'policy.npz')):
            print(f'arm_push_real: missing weights at {path}', file=sys.stderr)
            return 1
        policy = PushPolicy(path)
    runner = PushRunner(policy)
    ik = FrameTaskIK(collision=False)
    sph = TorsoFrameIK(collision=False)

    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState

    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('arm_push_real')
    if args.enable_motors and _clock_present(node):
        print('arm_push_real: refusing motors because /clock is on this domain '
              '(a simulator is running).', file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 2
    if args.sim and not _clock_present(node, timeout=3.0):
        print('arm_push_real: --sim refuses: no /clock on this domain (start the sim first).',
              file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 2
    if args.enable_motors and not args.yes and not _confirm():
        print('aborted', file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    layout = load_layout(os.path.join(src, 'config', 'h12_skin_suit.yaml'))
    listener = SensorListener(node, layout)
    sockets = [arm_sockets(s) for s in SIDES]
    arm_skins = {sk for row in sockets for sk, _ in row}
    # a socket's frame is new when its row changes; one that never returned anything is empty
    state = {'r': np.zeros((2, N_CHIPS, 64), np.uint16), 'fresh': np.zeros((2, N_CHIPS), bool),
             'live': np.zeros((2, N_CHIPS), bool)}
    where = {}
    for a, row in enumerate(sockets):
        for c, (sk, i) in enumerate(row):
            where.setdefault(sk, []).append((a, c, i))

    def on_skin(name, arr):
        if name not in arm_skins:
            return
        for a, c, i in where[name]:
            if i >= len(arr):
                continue
            row = np.asarray(arr[i], np.uint16)
            if not np.array_equal(row, state['r'][a, c]):
                state['fresh'][a, c] = True
                state['r'][a, c] = row
            if row.any():
                state['live'][a, c] = True

    listener.on_skin(on_skin)
    touches = []
    for spec in args.sim_touch:
        chip, _, start = spec.partition('@')
        skin, _, idx = chip.partition('/')
        hit = [(a, c) for a, c, i in where.get(skin, []) if i == int(idx)]
        if not hit:
            print(f'arm_push_real: --sim-touch {spec}: no arm socket {chip}', file=sys.stderr)
            return 2
        touches.append((*hit[0], float(start or 4.0)))
    touch_rng = np.random.default_rng(0)

    def sim_touch(readings, fresh, t):
        """Overlay the scripted hands: about half of a 12-zone patch returns, as a real hand does."""
        patch = np.array([18, 19, 20, 26, 27, 28, 34, 35, 36, 42, 43, 44])
        for a, c, t0 in touches:
            u = t - CAL_S - t0
            if u < 0 or u > 5.0:
                continue
            d = 250 - 220 * min(u / 1.5, 1.0) if u < 3.5 else 30 + 220 * min((u - 3.5) / 1.0, 1.0)
            on = patch[touch_rng.random(len(patch)) > 0.45]
            readings[a, c, on] = np.clip(d + touch_rng.normal(0, 3, len(on)), 1, None).astype(np.uint16)
            fresh[a, c] = True
    latest = {'msg': None, 't': 0.0}

    def on_js(msg):
        latest['msg'] = msg
        latest['t'] = time.monotonic()

    node.create_subscription(JointState, args.joint_states, on_js, qos_profile_sensor_data)
    low_pub = leg_pub = None
    LowCmd = None
    if args.enable_motors or args.sim:
        from unitree_hg.msg import LowCmd as _LowCmd
        LowCmd = _LowCmd
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE)
        low_pub = node.create_publisher(LowCmd, args.low_cmd, qos)
        if args.sim:
            leg_pub = node.create_publisher(LowCmd, '/safety/lowcmd_lower_in', qos)

    ramp = RAMP_V.copy()
    if not args.sim:
        ramp[0] = 0.0          # real robot: never command the torso away from the start angle
    cmd_dt = 1.0 / CMD_HZ
    policy_dt = 1.0 / max(float(args.rate), 1.0)
    slots = (TORSO_SLOT,) + LEFT_SLOTS + RIGHT_SLOTS
    run = {'t0': None, 'integ': None, 'torso': 0.0, 'sent': None, 'vel': None,
           'goal': None, 'rate': np.zeros((2, 2)), 'leg_sent': None,
           'commit': np.zeros(2), 'oppose_s': np.zeros(2),
           'q_pol': None, 'policy_t': None, 'last_print': 0.0, 'cal': 0}
    move = np.array([args.arms in ('both', 'left'), args.arms in ('both', 'right')])

    def publish(cmd, vel=None):
        msg = _cap_upper_gains(fill_lowcmd(
            LowCmd(), np.asarray(cmd[8:15], np.float32),
            np.asarray(cmd[1:8], np.float32), float(cmd[0]), enabled=True))
        msg.motor_cmd[12].kp = 200.0
        msg.motor_cmd[12].kd = 10.0
        if vel is not None:
            for k, slot in enumerate(slots):
                msg.motor_cmd[slot].dq = float(vel[k])
        low_pub.publish(msg)

    node.get_logger().info(
        f'arm_push_real {path}  domain {domain}  arms {args.arms}  '
        f'motors={"ON " + args.low_cmd if args.enable_motors else "SIM " + args.low_cmd + " + /safety/lowcmd_lower_in" if args.sim else "off (dry-run)"}')

    def tick():
        now = time.monotonic()
        if leg_pub is not None:
            q_legs = _joints(latest['msg'], LEGS)
            if q_legs is not None:
                if run['leg_sent'] is None:
                    run['leg_sent'] = np.asarray(q_legs, np.float64)
                run['leg_sent'] = _slew(run['leg_sent'], DEBUG_LEGS, cmd_dt, 0.35)
                run['leg_sent'] = np.clip(run['leg_sent'], q_legs - _LEG_MARGIN, q_legs + _LEG_MARGIN)
                leg_pub.publish(_fill_lower(LowCmd(), run['leg_sent']))
        msg = latest['msg']
        age = now - latest['t'] if latest['t'] else math.inf
        q_l, q_r, q_t = _joints(msg, LEFT), _joints(msg, RIGHT), _joints(msg, (TORSO,))
        if q_l is None or q_r is None or q_t is None or age > args.joint_timeout:
            node.get_logger().warning('waiting for /joint_states (torso + both arms)',
                                      throttle_duration_sec=1.0)
            return
        q14 = np.concatenate([q_l, q_r]).astype(np.float64)
        measured = np.concatenate([[float(q_t[0])], q14])
        if run['integ'] is None:
            run['t0'] = now
            run['policy_t'] = now
            run['torso'] = 0.0 if args.sim else float(q_t[0])
            torso = run['torso']
            run['integ'] = PushIntegrator(
                q14, ik.lo, ik.hi,
                pose_ok=lambda q: sph.self_clearance(np.concatenate([[torso], q])) > 0.015,
                v_out=[0.70, 0.40], v_in=[0.40, 0.22], a_max=[1.4, 0.6], hold_s=0.40)
            run['sent'] = measured.copy()
            run['vel'] = np.zeros_like(measured)
            run['goal'] = measured.copy()
            run['q_pol'] = q14.copy()
            node.get_logger().info(f'start pose {np.round(q14, 2).tolist()}  torso {torso:+.2f}; '
                                   f'calibrating {CAL_S:.0f} s, keep clear of the arms')
        integ = run['integ']
        run['sent'], run['vel'] = _shape_cmd(
            run['sent'], run['vel'], run['goal'], measured,
            cmd_dt, ramp, _A_CMD, _UPPER_MARGIN)
        if low_pub is not None:
            publish(run['sent'], run['vel'])
        t = now - run['t0']
        if now - run['policy_t'] >= policy_dt:
            pdt = min(now - run['policy_t'], 0.25)
            run['policy_t'] = now
            qd14 = (q14 - run['q_pol']) / pdt
            run['q_pol'] = q14.copy()
            fresh = state['fresh'] & state['live']
            state['fresh'][:] = False
            readings = np.where(state['live'][..., None], state['r'], 0).astype(np.uint16)
            if touches:
                sim_touch(readings, fresh, t)
            if t < CAL_S:
                runner.filter.calibrate(readings)
                runner.filter.update(readings, fresh, t)
                run['cal'] += 1
                run['goal'] = np.concatenate([[run['torso']], integ.q0])
                run['rate'] = np.zeros((2, 2))
                run['commit'][:] = 0.0
                run['oppose_s'][:] = 0.0
            else:
                off = integ.off.copy()
                rate = runner.rate(readings, fresh, q14, qd14, off, t) * RATE_SCALE
                rate[~move] = 0.0
                # Far or empty readings were driving both arms to the forward
                # stop. Only a return inside _ACT_MM may start or hold a swing.
                near = runner.filter.nearest()
                for a in range(2):
                    d = near[a][near[a] > 0]
                    if len(d) == 0 or float(d.min()) > _ACT_MM:
                        rate[a] = 0.0
                held, run['commit'], run['oppose_s'] = _commit_rate(
                    rate, run['rate'], run['commit'], run['oppose_s'], off, pdt)
                alpha = pdt / (_TAU_RATE + pdt)
                run['rate'] = run['rate'] + alpha * (held - run['rate'])
                run['goal'] = np.concatenate([[run['torso']], integ.step(run['rate'], pdt)])
        if now - run['last_print'] > 0.5:
            run['last_print'] = now
            near = runner.filter.nearest()
            parts = []
            for a, side in enumerate(SIDES):
                o, r = integ.off[a], run['rate'][a]
                d = near[a][near[a] > 0]
                what = ('BACK' if r[0] > 0.02 else 'FWD' if r[0] < -0.02 else
                        'RETURN' if np.abs(integ.vel[a]).max() > 0.01 else 'HOLD' if np.abs(o).max() > 0.02 else 'idle')
                parts.append(f'{side[0].upper()}: {what:6s} pitch {o[0]:+.2f} elbow {o[1]:+.2f} '
                             f'rate {r[0]:+.2f}/{r[1]:+.2f} near {int(d.min()) if len(d) else "-"} mm '
                             f'chips {int(state["live"][a].sum())}')
            lag = float(np.max(np.abs(run['goal'] - run['sent'])))
            node.get_logger().info(
                ('CALIBRATING  ' if t < CAL_S else '') + '  |  '.join(parts)
                + f'  |  cmd L pitch {run["sent"][1]:+.2f} R pitch {run["sent"][8]:+.2f} '
                f'({"ramping " + format(lag, ".2f") if lag > 0.02 else "at goal"})  '
                f'motors={"on" if args.enable_motors else "sim" if args.sim else "off"}')

    node.create_timer(cmd_dt, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if args.enable_motors and run['sent'] is not None and low_pub is not None:
            publish(run['sent'])
            print('[arm_push_real] exiting: safety holds the last pose; estop to release',
                  file=sys.stderr)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
