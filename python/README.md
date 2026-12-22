# Bonk in Python

- `bonk_sim.py` runs robots in a scanned room, using the `bonk` command. One file, no
  dependencies: see [Robots from Python](../README.md#robots-from-python).
- `bonk-teleop` (`src/`) is the computer side of [Bonk Teleop](../docs/TELEOP.md): it pairs
  with the phone, simulates the arm and records LeRobot datasets. The rest of this page is
  about it.

## Your own robot

To drive a **simulated** arm of your own, give its MJCF file to the
[Lab](../docs/LAB.md): `bonk-teleop lab --robot arm.xml`. For a real one:

```python
import time
import numpy as np
from bonk_teleop.link import PhoneLink
from bonk_teleop.teleop import Limits, TeleopMapper

limits = Limits(low=np.array([0.2, -0.3, 0.02]), high=np.array([0.6, 0.3, 0.5]), speed=0.25)
mapper = TeleopMapper(limits=limits)
mapper.reset(tool_position, tool_rotation)        # where the tool is now, in the base frame

with PhoneLink() as link:                         # QR code at http://localhost:8765
    while True:
        target = mapper.step(*link.latest(), time.monotonic())
        send_to_robot(target.pos, target.rot, target.grip)   # yours: IK, then joints
        time.sleep(1 / 60)
```

`link.show(rgb)` puts a picture on the phone, `link.commands()` returns button presses, and
`PhoneLink(camera=True)` with `link.camera_frame(t)` gives the phone's video.

`DatasetWriter` in `recorder.py` writes the dataset for any robot; `app.py` shows it in use.

## Tests

```sh
uv run pytest                                                             # a few minutes
BONK_TELEOP_ALL=1 uv run pytest tests/test_sim.py                         # every robot and task
uv run --with 'lerobot[dataset]==0.7.1' pytest tests/test_lerobot_compat.py  # large download
tests/ros2.sh                                                             # needs Docker
```
