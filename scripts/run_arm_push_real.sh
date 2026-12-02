#!/usr/bin/env bash
# Arm push-away on the real H1-2. Dry-run unless you pass --enable-motors.
# Pick a model with one of:
#   ./run_arm_push_s0.sh    ./run_arm_push_s1.sh    ./run_arm_push_s2.sh
#   ./run_arm_push_elbow.sh
# s2 is the shoulder model to use. The elbow script also bends the forearm.
#
# Dry-run (prints the command, publishes nothing). Robot in the debug pose:
#   ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh
#
# Motors (domain 0 only, type ENABLE, e-stop in hand, golem_safety already up):
#   ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh --enable-motors
#
# Stop frame_task_server before the real run. Skins must already be publishing
# /skin/<name>/tof (ros2 launch golem_skins skins_real.launch.py).
# The torso yaw is held at whatever angle the robot already has.
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
export GOLEM_ROOT="$ROOT"
export GOLEM_SKINS_POLICIES="$HERE"
export GOLEM_ARM_PUSH_POLICY="${GOLEM_ARM_PUSH_POLICY:-$HERE/arm_push_s2}"
export GOLEM_SKINS_POLICY_SRC="${GOLEM_SKINS_POLICY_SRC:-$HOME/h12-proximity-skin/core_ws/src/golem_proximity_skin}"
# Real robot is domain 0. Set ROS_DOMAIN_ID=1 only for a sim dry-run.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

fail() { echo "run_arm_push_real: $*" >&2; exit 1; }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,16p' "$0" >&2
    exit 0
fi

py="${GOLEM_SKINS_VENV:-$HOME/h12-proximity-skin/.venv-ros/bin/python}"
[ -x "$py" ] || fail "missing $py (set GOLEM_SKINS_VENV)"

ros_setup=""
for d in lyrical humble jazzy; do
    if [ -f "/opt/ros/$d/setup.bash" ]; then
        ros_setup="/opt/ros/$d/setup.bash"
        break
    fi
done
[ -n "$ros_setup" ] || fail "no /opt/ros/*/setup.bash"
unitree="${UNITREE_WS:-$HOME/unitree_ws}"
[ -f "$unitree/install/setup.bash" ] || fail "missing $unitree/install (unitree_hg); set UNITREE_WS"
if [ -f "$ROOT/core_ws/cyclonedds.xml" ]; then
    cyclone="$ROOT/core_ws/cyclonedds.xml"
else
    cyclone="$HOME/GOLEM/core_ws/cyclonedds.xml"
fi
[ -f "$cyclone" ] || fail "missing cyclonedds.xml"

echo "run_arm_push_real: domain $ROS_DOMAIN_ID  $($py -c 'import sys; print(sys.executable)')" >&2
set +u
# shellcheck disable=SC1090
source "$ros_setup"
# shellcheck disable=SC1091
source "$unitree/install/setup.bash"
set -e
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="file://$cyclone"
export PYTHONPATH="$ROOT/core_ws/src/golem_skins:$GOLEM_SKINS_POLICY_SRC${PYTHONPATH:+:$PYTHONPATH}"
exec "$py" -m golem_skins.arm_push_real "$@"
