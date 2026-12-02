#!/usr/bin/env bash
# Flow-matching push model. Same task as s2: the shoulder swings away from a
# nearby object. The elbow stays nearly still. Torso yaw is held.
# Dry-run unless you pass --enable-motors.
#
#   ROS_DOMAIN_ID=0 ./run_arm_push_flow.sh
#   ROS_DOMAIN_ID=0 ./run_arm_push_flow.sh --enable-motors
#
# Start in the debug pose (arms out, forearms level). golem_safety must already
# be up. Stop frame_task_server. E-stop in hand. Type ENABLE when asked.
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GOLEM_ARM_PUSH_POLICY="$HERE/arm_push_flow"
exec "$HERE/run_arm_push_real.sh" "$@"
