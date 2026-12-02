#!/usr/bin/env bash
# Shoulder push model, training seed 2. This is the one to run. Dry-run unless
# you pass --enable-motors. The shoulder swings away from a nearby object.
# The elbow stays nearly still. Torso yaw is held where the robot already is.
#
#   ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh
#   ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh --enable-motors
#
# Start in the debug pose (arms out, forearms level). golem_safety must already
# be up. Stop frame_task_server. E-stop in hand. Type ENABLE when asked.
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GOLEM_ARM_PUSH_POLICY="$HERE/arm_push_s2"
exec "$HERE/run_arm_push_real.sh" "$@"
