# Bonk Teleop

**Hold your phone like a magic wand and a robot arm follows it.** Teach it a task,
and each go is saved as a training episode in the
[LeRobot](https://github.com/huggingface/lerobot) dataset format. No VR headset, no
leader arm, and no robot needed to start: the arm is simulated on your computer.

<img src="teleop-ios.png" width="280" alt="The iPhone app driving a simulated Panda arm in the coffee-pouring task">

## Start

On your computer (macOS or Linux, with [uv](https://docs.astral.sh/uv/)):

```sh
cd python
uv run bonk-teleop demo --task pour                       # watch it work, no phone needed
uv run bonk-teleop sim --task pour --dataset ~/pour-data  # shows a QR code for your phone
```

The first run downloads the robot model (from MuJoCo Menagerie, a pinned commit).

On your phone, build the app (there is no store release yet) and scan the code:

- **iPhone:** `cd apps/ios-teleop && xcodegen && open BonkTeleop.xcodeproj`, then run on the phone.
- **Android** (needs [ARCore](https://developers.google.com/ar/devices)):
  `cd apps/android && ./gradlew installDebug`

Phone and computer must be on the same network. Then:

1. **Hold the pad** and move the phone. Let go and the arm stops; move your hand back
   and take hold again, like lifting a mouse.
2. **Slide down or pinch** to close the gripper.
3. Tap **Record**, do the task, tap **Save** (or **Discard**). The scene resets.

If forward feels wrong, point the phone where you want forward to be and choose
**Set forward direction** in the menu.

| Task | Panda | SO-101 |
|---|---|---|
| `cube`: put the cube in the tray | yes | yes |
| `pour`: pour coffee beans from a cup into a bowl | yes | runs, not shown to be doable |
| `towel`: fold a towel in half | yes | runs, not shown to be doable |

"Yes" means a scripted phone completes it over the real control path (`test_sim.py`).

## Use the data

```python
from lerobot.datasets import LeRobotDataset
data = LeRobotDataset("you/pour", root="/Users/you/pour-data")
data.push_to_hub()   # optional: share it
```

Each frame, at 30 fps, has joint positions (radians; gripper 0 open .. 1 closed), the
command as `action`, and front and wrist video. `--phone-camera` adds the phone's own
view, matched by capture time. The raw phone motion is kept under `teleop.*`, which
LeRobot policies ignore.

## Other robots

**ROS 2** publishes a target pose, a twist for MoveIt Servo, and the gripper:

```sh
python3 -m venv --system-site-packages ~/bonk && ~/bonk/bin/pip install ./python
source /opt/ros/jazzy/setup.bash
~/bonk/bin/python -m bonk_teleop.adapters.ros2 --ros-args -p base_frame:=base_link -p tool_frame:=tool0
```

**Isaac Lab:** `Se3Phone` replaces `Se3Keyboard`. See
[isaaclab.py](../python/src/bonk_teleop/adapters/isaaclab.py).

**Anything else in Python:** see [python/README.md](../python/README.md).

> **Before a real robot:** none has been driven with this yet. Letting go, a lost
> connection or lost tracking freezes the target, but that is not an emergency stop.
> Keep a hardware one within reach, and start slow.

## Privacy

Everything stays between the phone and the computer: no account, cloud or STUN server.
Only someone who has seen the QR code can connect. Phone video leaves the phone only
with `--phone-camera`, and the app says when it does.

## What has been tested

| | Checked by |
|---|---|
| Tasks completed end to end; recorded actions, replayed, repeat the task | `python/tests/test_sim.py` |
| WebRTC link, pairing, refused and replayed offers, camera timing | `python/tests/test_link.py` |
| LeRobot 0.7.1 reads, batches and resumes the dataset | `python/tests/test_lerobot_compat.py` |
| ROS 2 Jazzy: poses, twists, gripper and images on real topics | `python/tests/ros2.sh` |
| iPhone app code pairs, drives and records, in the simulator | `apps/ios-teleop/test.sh` |
| Android wire format and gripper logic; the app builds | `./gradlew testDebugUnitTest` |

**Not tested yet:** either app on a physical phone, so ARKit and ARCore tracking, real
camera video, QR scanning and haptics are unproven. The Android app has never been
started. Nor have real Isaac Lab or a real robot been tried. See
[GAPS](GAPS.md).

## Others doing this

Phone teleoperation is not new, and these may suit you better:

- **[LeRobot phone teleop](https://huggingface.co/docs/lerobot/phone_teleop)** drives a
  real arm, through the HEBI Mobile I/O app on iOS or WebXR on Android.
- **[TeleDex](https://pypi.org/project/teledex/)** is an iPhone app that streams poses to
  MuJoCo and other simulators.
- **[COBALT](https://arxiv.org/abs/2605.19138)** is a cloud platform for collecting
  demonstrations from phones at scale.

Bonk Teleop's take is one app on both platforms, the robot's view on the phone, and a
finished LeRobot dataset with nothing but a laptop, all on your own network.

## Layout

`python/` link, simulator, recorder, adapters · `apps/ios-teleop` · `apps/android` ·
[`protocol/`](../protocol/PROTOCOL.md) wire format and shared test vectors ·
[ADR-0008](adr/0008-teleop.md) why it is built this way
