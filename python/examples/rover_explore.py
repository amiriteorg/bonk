"""A rover explores the scanned messy room with a lidar-only policy written
in Python, while a quadcopter patrols above it. Run from the repo root:

    cargo build --release -p bonk-cli
    python3 python/examples/rover_explore.py

Exits non-zero if the rover tips over, falls off the scan, or gets stuck.
"""

import math
import sys

sys.path.insert(0, __file__.rsplit("/examples/", 1)[0])
from bonk_sim import Sim  # noqa: E402


def wander(obs):
    scan = obs["lidar"]["lidar"]
    n = len(scan)

    def sector(a0, a1):
        return min((r for i, r in enumerate(scan) if a0 <= -math.pi + i * 2 * math.pi / n <= a1), default=math.inf)

    front, left, right = sector(-0.45, 0.45), sector(0.3, 1.4), sector(-1.4, -0.3)
    if obs["lidar"]["cliff"][0] > 0.15:
        l, r = -8, -3  # drop-off ahead
    elif front < 0.3:
        l, r = (-6, 6) if left > right else (6, -6)
    else:
        steer = max(-3, min(3, (min(left, 1) - min(right, 1)) * 4))
        l, r = 10 - steer, 10 + steer
    return {"joints": {"left_wheel_joint": {"velocity": l}, "right_wheel_joint": {"velocity": r}}}


def upright(obs):
    """World-up component of the robot's body z axis (1 = level, 0 = on its side)."""
    x, y, z, w = obs["base"]["orientation"]
    return 2 * (y * z - w * x)


def main():
    with Sim("room") as sim:
        rover = sim.add_robot("rover", at=(0.2, 0.75), yaw=0.3)
        drone = sim.add_robot("drone", at=(-0.6, 0.3))
        start = sim.obs(rover)["base"]["position"]
        path, last = 0.0, start
        for k in range(20 * 10):  # 20 s, controller at 10 Hz
            t = k / 10
            obs = sim.step(12, {
                rover: wander(sim.obs(rover)),
                drone: {"setpoint": {"position": [-0.6 + 0.4 * math.cos(0.5 * t), 0.7, 0.3 + 0.4 * math.sin(0.5 * t)]}},
            })
            p = obs[rover]["base"]["position"]
            path += math.dist(p, last)
            last = p
            up = upright(obs[rover])
            if up < 0.8:
                sys.exit(f"rover tipped over at t={t:.1f}s (up·y={up:.2f})")
            if not (-0.02 < p[1] < 0.2):
                sys.exit(f"rover left the floor at t={t:.1f}s: {p}")
        d = obs[drone]
        print(f"rover drove {path:.2f} m in {sim.time:.0f} s; drone at {[round(v, 2) for v in d['base']['position']]}, "
              f"altimeter {d['lidar']['altimeter'][0]:.2f} m")
        moved = [o for o in sim.objects() if o["position"] and o["label"] != "object"]
        print(f"{len(sim.objects())} scanned objects; e.g. {moved[0]['label']} at {[round(v, 2) for v in moved[0]['position']]}" if moved else "")
        if path < 1.0:
            sys.exit(f"rover got stuck ({path:.2f} m)")
        if abs(d["base"]["position"][1] - 0.7) > 0.15:
            sys.exit("drone lost altitude")


if __name__ == "__main__":
    main()
