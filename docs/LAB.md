# Bonk Lab

**One page to try robots, ways of driving them, and ways of teaching them.** Everything is
simulated on your computer. Drive with your phone, or with a keyboard or gamepad and no phone.

![A Unitree G1 lifting a pot with both hands beside the synthetic scanned desk](lab.jpg)

```sh
cd python
uv run bonk-teleop lab                                  # opens the page
uv run bonk-teleop lab --robot g1 --task lift           # start with the humanoid
uv run bonk-teleop lab --room ~/bonk-scans/desk.bonk    # in a room you scanned
uv run bonk-teleop lab --robot path/to/my_arm.xml       # your own arm
```

`W` `A` `S` `D` move, `E` `Q` go up and down, `J` `L` turn, `Space` grips. Drag to look around.
Robot, task and control mode can be changed while it runs. Each robot and task you record gets
its own [LeRobot dataset](TELEOP.md#use-the-data) in `~/bonk-lab`.

## Robots and tasks

17 robots, 8 tasks. Each number is how many of 4 random layouts a scripted phone completes over
the real control path; – is none. `bonk-teleop robots` prints this too, and the page says which
ones may be out of reach.

| | cube | stack | insert | drawer | pour | towel | handover | lift |
|---|---|---|---|---|---|---|---|---|
| Franka Panda (`panda`) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| SO-101 (`so101`) | 4 | 4 | 2 | – | – | – | – | – |
| SO-100 (`so100`) | 4 | 4 | 4 | – | – | – | 4 | 4 |
| UFACTORY xArm7 (`xarm7`) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| UR5e + 2F-85 (`ur5e`) | 4 | 4 | 4 | 4 | – | 4 | 4 | 4 |
| Kinova Gen3 + 2F-85 (`gen3`) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| KUKA iiwa 14 + 2F-85 (`iiwa14`) | 4 | 4 | 4 | 4 | – | 4 | – | 4 |
| Franka FR3 + 2F-85 (`fr3`) | 4 | 4 | 4 | 4 | 4 | 4 | – | 4 |
| AgileX Piper (`piper`) | 4 | 4 | – | – | – | – | – | – |
| I2RT YAM (`yam`) | 4 | 4 | 4 | – | 1 | – | – | – |
| ARX L5 (`arx-l5`) | 4 | 4 | – | – | – | – | – | – |
| ViperX 300 S (`vx300s`) | 4 | 4 | 4 | 4 | 4 | – | – | 4 |
| WidowX 250 S (`wx250s`) | 4 | 4 | 4 | 4 | 4 | – | 4 | 4 |
| Trossen WidowX AI (`wxai`) | 4 | 4 | 4 | – | – | 4 | – | – |
| Seeed reBot (`rebot`) | 4 | 4 | 4 | 4 | – | – | – | 4 |
| ROBOTIS OMY + 2F-85 (`omy`) | 4 | 4 | 4 | – | – | 4 | – | 4 |
| Unitree G1 + 2F-85 (`g1`) | 4 | 4 | 4 | 1 | – | 4 | – | 4 |

The models are from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
Arms sold without a gripper have a Robotiq 2F-85, and so does the G1: its own hands' long
fingers reach the table before they can pinch something this small. The G1's legs do not move.
`handover` and `lift` use two arms: choose which one your hand moves, or both in mirror image.

**Your own arm** needs an MJCF file with a position actuator for each joint and then one for the
gripper. Bonk works out where the fingertips are, which way they close and how far it reaches.

## Control modes

| Mode | What it does | Idea from |
|---|---|---|
| Follow | the gripper copies your hand | |
| Assisted | guesses what you are reaching for and bends your path towards it; a firm pull wins | shared autonomy: [Javdani et al. 2015](https://arxiv.org/abs/1503.07619) |
| Precise | slow movements become smaller, quick ones stay full size | PRISM, Frees et al. 2007 |
| Straight lines | one axis at a time, gripper kept level | virtual fixtures, Rosenberg 1993 |
| Joystick | lean the phone and it keeps going | rate control |
| First person | away from you is the way the gripper points | |

A simulated operator with a shaky hand, who sees everything 0.2 s late and misjudges positions
by 15 mm, does the cube, stack and insert tasks 10 of 10 times in every mode. At 30 mm, helping
matters:

| 30 mm off | cube | stack | insert |
|---|---|---|---|
| Follow | 1 of 10 | 0 of 10 | 1 of 10 |
| Assisted | 10 of 10 | 4 of 10 | 8 of 10 |

Assisted uses the true positions of the objects, which only a simulator knows. **No person has
compared the modes yet.**

## Let something else drive

- **Script** follows a written plan. **My recordings** bends your best-matching recording to fit
  the scene as it is now, so showing a task once is enough to have it repeated.
- **Take over**: hold the arm and it is yours; let go and the policy carries on from there
  ([HG-DAgger](https://arxiv.org/abs/1810.02890)). `teleop.clutch` is 1 on the frames you drove.
- **Nudge**: your movement is added to the policy's instead, the idea behind two 2026 papers,
  [BlenDAgger](https://arxiv.org/abs/2609.37599) and [SAPS](https://arxiv.org/abs/2606.15568).
  Ours is a simple version that adds the movements and lets yours fade within a second.

## From one demonstration to a policy

```sh
uv run bonk-teleop multiply ~/bonk-lab/panda-cube ~/many --count 150 --push
uv run --with 'lerobot[dataset]==0.7.1' bonk-teleop train ~/many ~/policy   # Python 3.12, 1 GB
uv run --with 'lerobot[dataset]==0.7.1' bonk-teleop eval ~/policy
uv run --with 'lerobot[dataset]==0.7.1' bonk-teleop lab --policy ~/policy   # run it, correct it
```

`multiply` cuts a recording where the gripper closes and opens, moves each piece along with the
object it is about, and keeps the result only if the task succeeds in simulation
([MimicGen](https://arxiv.org/abs/2310.17596)). `--robot ur5e` replays it on another arm. From one
Panda recording, 20 of 20 new layouts worked for each of the cube, stack, insert, drawer, pour,
handover and lift tasks, and 20 of 20 on a UR5e (cube), a Gen3 (stack) and an xArm7 (insert). It
does **not** carry over to the much smaller SO-101 (0 of 20).

`train` is LeRobot's [ACT](https://arxiv.org/abs/2304.13705), and saves an ordinary LeRobot
checkpoint. It sees only the cameras and the joints.

**Result:** one recording of the cube task became 150, and a policy trained on those for 46
minutes on an Apple M5 Pro (`--steps 10000`). Layouts and nudges were new to it:

| Succeeded | plain | shoved | shoved, and missed grasps (`--push`) |
|---|---|---|---|
| Left alone | 47 of 50 | 50 of 50 | 50 of 50 |
| Nudged 0.6 cm off course for a second, just before the grasp | 12 of 12 | 12 of 12 | 12 of 12 |
| Nudged 1.5 cm | 7 of 12 | 12 of 12 | 12 of 12 |
| Nudged 3.5 cm | 0 of 12 | 2 of 12 | 12 of 12 |
| Started just after closing on nothing | not tried | 1 of 24 | 24 of 24 |

A policy that has only seen things go right does not know what to do when they go wrong. So `--push`
does two things while it repeats your recording. It shoves the arm now and then, but records the
command that was right without the shove, so the policy learns to come back
([DART](https://arxiv.org/abs/1703.09327)). And it starts one episode in three with the gripper
closed on nothing beside the object, so the policy learns to try again. The last
row starts the way those episodes do, on other layouts; the nudges were never trained on.

The last column was repeated with other layouts and another random start: 50 of 50 left alone, 12, 12
and 10 of 12 nudged, 24 of 24 after a missed grasp. The other columns are one training run each.

Stacking two blocks, from one recording: with the shoves only it worked on 50 of 50 new layouts, but
on 1 of 24 after a missed grasp. With `--push` as it is now, on 49 of 50 and on 21 of 24.

It needs a file of object positions that Bonk saves next to each recording, in `bonk/`. LeRobot
ignores that folder. Datasets recorded before the Lab do not have it.

## In your own room

`--room` takes a `.bonk` scan. The arm goes on a clear desk if there is one big enough, and
otherwise on the floor with its own table. The scan is drawn as real Gaussian splats, in the same
picture as the robot: they hide each other, and the robot throws a shadow on the scan (the idea
of [SplatSim](https://arxiv.org/abs/2409.10161)). It is solid where it was scanned. **Recordings made this way show your room**: think before sharing them.

The things in the scan cannot be picked up; the task brings its own. Besides the synthetic desk
and room, it was tried on three public captures of real rooms. Robots did the cube task in a
living room and on a kitchen table. The third, a cluttered counter, had no clear spot, and the
Lab says so. No scan made with Bonk Scan has been tried yet.

## Checked by

`python/tests/test_lab.py` (modes, keyboard, taking over, nudging, switching, scans, splats, multiplying,
your own arm), `test_sim.py` (robots and tasks; `BONK_TELEOP_ALL=1` runs all that work) and
`test_lerobot_compat.py` (a policy trains, saves and runs). What is missing is in [GAPS](GAPS.md).
