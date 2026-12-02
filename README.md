# Arm push-away

A proximity skin on a Unitree H1-2 sees an object before it touches the arm. This project moves that arm out of the way.

A small network reads the recent skin frames and the arm joints and outputs a shoulder-pitch rate. A positive rate swings the arm backward. A negative rate swings it forward. The elbow stays still. A wrapper turns that rate into a smooth motor command: it holds a direction through a brief flicker, ignores a return farther than about 400 mm, and publishes the joint command at 100 Hz so the arm eases up to speed and eases back down.

Three networks were trained on the same simulated approaches:

| Directory | What it is | Run it with |
|---|---|---|
| `policies/arm_push_s2` | The perceptron that ran on the real robot | `run_arm_push_s2.sh` |
| `policies/arm_push_act` | An action-chunking transformer, scored in simulation | `run_arm_push_act.sh` |
| `policies/arm_push_flow` | A flow-matching network, scored in simulation | `run_arm_push_flow.sh` |

`s2` is the one to run on the robot. The other two use the same wrapper. In the GOLEM simulator they did not follow the hand the way the perceptron does, so treat a motors run of those two as a new experiment, not as a repeat of the working trial.

The shell scripts in `scripts/` are the ones that start a run. On the robot computer the live copies are `~/GOLEM-skins/policies/`. Run them from that directory. They expect the rest of the GOLEM-skins stack, ROS, and `~/h12-proximity-skin/.venv-ros` to already be installed.

## Before a real run

Domain 0 is the real robot. Domain 1 is the simulator. `--enable-motors` is refused while a simulator is on the domain.

On the robot, leave these two terminals running. Do not Ctrl+C them.

```bash
ROS_DOMAIN_ID=0 ros2 launch golem_bringup h12_safety_grippers.launch.py
```

```bash
ROS_DOMAIN_ID=0 ros2 launch golem_bringup h12_state.launch.py
```

The arms start in the debug pose: out to the sides, forearms level. If they are hanging down, bring `frame_task_server` up and then, on this computer:

```bash
cd ~/GOLEM-skins/policies
ROS_DOMAIN_ID=0 ./run_h12_debug_pose.sh
```

Stop `frame_task_server` before the policy. It also publishes `/safety/lowcmd_upper_in`, and a second writer latches the safety stop. Leave the safety node and the joint-state node running. E-stop in hand. Use a 6 ft pole.

The skin driver on this computer is not `ros2 launch` (that install was built for Humble, and ROS here is Lyrical). Leave this running:

```bash
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/GOLEM-skins/core_ws/cyclonedds.xml
export PYTHONPATH=$HOME/GOLEM-skins/core_ws/src/golem_skins:$PYTHONPATH
~/h12-proximity-skin/.venv-ros/bin/python -m golem_skins.real_driver
```

## Dry run

Prints the command and publishes nothing.

```bash
cd ~/GOLEM-skins/policies
ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh
```

Both arms should say `idle` until something is inside about 400 mm. `FWD` is a forward swing. `BACK` is a backward swing. A front touch should print `BACK`.

The same dry run for the other two networks:

```bash
ROS_DOMAIN_ID=0 ./run_arm_push_act.sh
ROS_DOMAIN_ID=0 ./run_arm_push_flow.sh
```

## Motors

Stop `frame_task_server` first. E-stop in hand. The script asks you to type `ENABLE`.

```bash
cd ~/GOLEM-skins/policies
ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh --enable-motors
```

```bash
ROS_DOMAIN_ID=0 ./run_arm_push_act.sh --enable-motors
ROS_DOMAIN_ID=0 ./run_arm_push_flow.sh --enable-motors
```

To keep the log:

```bash
ROS_DOMAIN_ID=0 ./run_arm_push_s2.sh --enable-motors 2>&1 | tee ~/arm_push_s2_real.log
```

## Simulator

Start the GOLEM sim on domain 1 first (`run_golem_skins_sim.sh --skins`). Do not press Space or Enter in the MuJoCo window. Then:

```bash
cd ~/GOLEM-skins/policies
ROS_DOMAIN_ID=1 ./run_arm_push_s2.sh --sim
```

`--enable-motors` will refuse to run in that case.

## What is in this repo

- `scripts/` — `run_arm_push_real.sh` plus the s2, ACT, flow, and debug-pose scripts.
- `src/golem_skins/golem_skins/arm_push_real.py` — the real-robot and sim wrapper.
- `src/golem_proximity_skin/golem_proximity_skin/` — the perceptron (`push_policy.py`, `push_train.py`), the ACT and flow models (`push_alt.py`), the scripted tests (`push_accept.py`), and the geometric expert (`arm_push.py`).
- `policies/arm_push_s2`, `policies/arm_push_act`, `policies/arm_push_flow` — the weights.

The running copies on this computer are `~/GOLEM-skins` and `~/h12-proximity-skin`. Cloning this repo does not replace that stack.
