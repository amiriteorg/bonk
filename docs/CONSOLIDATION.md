# Consolidating the Bonk tools

Status: agreed 2026-12-22. Step 1 is done; nothing after it is built.

## The idea

One loop, and one file that travels through it:

**Scan** a room → **play** in its twin → **drive** a robot in it with your phone → **train** on what you recorded.

Today the loop breaks between play and drive. Bonk Teleop's arm stands at a made-up
table, not in your scanned room. Closing that gap is the point of consolidating. The rest
is tidying.

## What exists

All of it is in this repo. There are no other Bonk repos, open branches or pull requests.

| Tool | Where | State |
|---|---|---|
| Bonk Scan (iPhone) | `apps/ios` | On the owner's phone; five real scans made |
| Playground | `web/`, bonk.science | Live |
| `bonk` command | `crates/bonk-cli` | Works; built from source |
| `bonk_sim` (Python) | `python/` | Works; one file, no package |
| Bonk Teleop (iPhone, Android, computer) | `apps/ios-teleop`, `apps/android`, `python/` | Driven by hand from a real iPhone; Android never started |

## What overlaps

| Overlap | Proposal |
|---|---|
| Two physics engines: Rapier (Scan, playground, `bonk sim`) and MuJoCo (Teleop) | **Keep both.** Rapier runs in the browser and on the phone. MuJoCo does grasping, pouring and cloth folding. They share the `.bonk` file, not code. |
| Two iPhone apps using ARKit | **One app**, after Teleop has worked on a real phone |
| Two commands, `bonk` and `bonk-teleop` | **One front door:** `bonk teleop` starts `bonk-teleop` |
| Two Python codebases | **One package**, `bonk-robotics`: `bonk_sim` with no dependencies, Teleop as the `[teleop]` extra. (`bonk` is taken on PyPI.) |
| Two local web servers | **Leave.** One serves files; the other holds a pairing key and must stay private |
| Colours defined in four places | Falls to three when the apps merge. Not worth a tool |

## Does a scan work in Teleop's simulator?

Yes, tried on 2026-12-22 with the synthetic messy room (`room.bonk`), using throwaway code:

- 44,800 voxels merge into 2,812 boxes. MuJoCo runs the room, its 8 objects and an SO-101 at
  about 6× real time.
- The scripted phone put the cube in the tray on the scanned desk, 4 of 4 tries.

![An SO-101 arm holding a cube on the scanned desk](twin-teleop-spike.png)

It also showed the limits:

- **The scanned objects aren't graspable yet.** Seven of the eight are at least 12 cm across,
  and the Panda's gripper opens 8 cm; the eighth is a monitor. 2 cm voxels are also too coarse
  for a good grip. Start with Bonk's own cube, cup and towel placed in the scanned room.
- **The room looks like blocks.** A policy trained on that video would learn blocks.
- **The Panda had no free spot** on that desk. The SO-101 had 39.
- Real scans are untested, and their objects are known to be mostly junk ([GAPS](GAPS.md)).

## Steps

Each step is useful by itself.

1. **Add Teleop to the suite.** It uses the repo's shared folders: `python/` (next to
   `bonk_sim.py`), `apps/ios-teleop` until the apps merge, `apps/android` and `protocol/`.

   *Done when* CI is green on `main` and the README shows the loop.

2. **Prove Teleop on a real iPhone.** Install it the way Bonk Scan was, from the MacBook.
   *Done when* a person has finished the cube task and LeRobot opens the recording. If
   tracking feels bad, fix that before going on.
   *Status:* met on 2026-12-22. The control felt faulty in four ways; 0.1.1 fixes them and
   needs a second try by hand.

3. **Drive in your own room.** `bonk-teleop lab --room room.bonk` reads the scan directly, finds
   a free spot for the arm and records the scan's SHA-256 with each episode.
   *Done when* the cube task passes in CI on a synthetic scan, and by hand in one real scan.
   *Status:* the first half is done ([LAB](LAB.md)). No real scan has been tried. The scan's own
   objects stay part of the room.

4. **One front door.** `bonk teleop`, the Python package, one version number, and releases for
   Homebrew and PyPI.
   *Done when* someone without Rust can go from install to driving with two commands.

5. **One phone app, "Bonk".** Scan and Drive in one app. Phones without LiDAR, and Android, get
   Drive only. After a scan, the paired computer receives the twin directly, replacing
   `pull-scans.sh`. Keep the bundle ID `science.bonk.scan`, or the scans on the phone are lost.
   *Done when* scan → drive in that scan works without a cable.

6. **Make it look real.** The scan's splats are now drawn as flat patches behind the robot,
   which is recognisable but rough. Real splat rendering needs research; not promised.

## Rules that carry over

- Local-first: no cloud, account or STUN server.
- Real scans are never committed. **A dataset recorded in a scanned room shows that room**, so
  Teleop must say so before anyone shares one.
- Every README claim has a test, or is listed in GAPS.

## Not included

Genos and the other robots stay in their own repos. They can come in as robot models, like
any other arm.

## Decided by the owner, 2026-12-22

1. Teleop goes into the shared folders, not a folder of its own.
2. One phone app, built after Teleop has worked on a real iPhone.
