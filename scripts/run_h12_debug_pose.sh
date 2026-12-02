#!/usr/bin/env bash
# Move the real H1-2's arms to the debug pose through frame_task_server.
#
# The debug pose is the named config "home": every arm joint 0, arms out to the
# sides, forearms level. This sends the bringup's own start-up sequence
# (config/h12/robot.yaml startup_sequence), slowly, so the hands do not scrape
# the hips on the way:
#   init_1 -> init_2 -> init_3 -> home
#
# frame_task_server must already be running (h12_real_robot.launch.py or
# h12_control.launch.py) and golem_safety must be relaying it. The legs are
# not commanded. After the arms are at home, stop frame_task_server before an
# arm-push script, or the two will fight on /safety/lowcmd_upper_in.
#
#   ROS_DOMAIN_ID=0 ./run_h12_debug_pose.sh
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)

fail() { echo "run_h12_debug_pose: $*" >&2; exit 1; }

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
[ "$ROS_DOMAIN_ID" = 0 ] || fail "ROS_DOMAIN_ID must be 0 (the real robot); it is $ROS_DOMAIN_ID"

ros_setup=""
for d in lyrical humble jazzy; do
    if [ -f "/opt/ros/$d/setup.bash" ]; then
        ros_setup="/opt/ros/$d/setup.bash"
        break
    fi
done
[ -n "$ros_setup" ] || fail "no /opt/ros/*/setup.bash"

if [ -f "$ROOT/core_ws/cyclonedds.xml" ]; then
    cyclone="$ROOT/core_ws/cyclonedds.xml"
else
    cyclone="$HOME/GOLEM/core_ws/cyclonedds.xml"
fi
[ -f "$cyclone" ] || fail "missing cyclonedds.xml"

set +u
# shellcheck disable=SC1090
source "$ros_setup"
# shellcheck disable=SC1091
source "$ROOT/core_ws/install/setup.bash"
if ! ros2 interface show custom_ros_messages/action/NamedConfig >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$HOME/GOLEM/core_ws/install/setup.bash"
fi
set -e
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="file://$cyclone"

echo "run_h12_debug_pose: domain 0, asking frame_task_server for home (the debug pose)" >&2
if ! timeout 5 ros2 action info /named_config 2>/dev/null | grep -q "Action servers: 1"; then
    fail "no /named_config server. Start the H1-2 bringup first (it starts frame_task_server):
  ros2 launch golem_bringup h12_real_robot.launch.py
That launch already walks this same sequence on startup. If it is up and this still fails, the server is on another domain."
fi

# startup_sequence in golem_upper_ik/config/h12/robot.yaml. slow_mode is a quarter speed.
for name in init_1 init_2 init_3 home; do
    echo "run_h12_debug_pose: $name" >&2
    ros2 action send_goal /named_config custom_ros_messages/action/NamedConfig \
        "{config_name: $name, slow_mode: true, plan: false, duration: {sec: 0, nanosec: 0}}"
done

echo "run_h12_debug_pose: arms are at home (debug pose). Stop frame_task_server before ./run_arm_push_s2.sh" >&2
