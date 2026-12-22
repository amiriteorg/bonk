from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

import segno

from .link import PhoneLink, load_key


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bonk-teleop", description="Drive a simulated arm with your phone and record it.")
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("sim", "drive a simulated arm"), ("demo", "watch a scripted phone do the task, no phone needed")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--robot", choices=["panda", "so101"], default="panda")
        s.add_argument("--task", choices=["cube", "pour", "towel"], default="cube")
        s.add_argument("--dataset", type=Path, metavar="DIR", help="record episodes here as a LeRobotDataset v3.0")
        s.add_argument("--seed", type=int, help="make the object placement repeatable")
        s.add_argument("--port", type=int, default=8765)
        s.add_argument("--phone-camera", action="store_true", help="also record the phone's own camera")
        s.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
        if name == "sim":
            s.add_argument("--scale", type=float, default=1.0, help="robot metres per phone metre (default 1)")
            s.add_argument("--host-ip", help="address to put in the QR code, if the guess is wrong")
            s.add_argument("--new-key", action="store_true", help="unpair every phone")
        else:
            s.add_argument("--episodes", type=int, default=3)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    demo = args.command == "demo"
    if demo and (args.robot, args.task) not in {("panda", "cube"), ("panda", "pour"), ("panda", "towel"), ("so101", "cube")}:
        print("The scripted operator only knows the cube task on the so101. Drive the others with `sim`.", file=sys.stderr)
        return 2

    # MuJoCo is slow to import; fail on bad arguments first.
    from .app import SimApp
    from .sim.robots import ROBOTS
    from .sim.tasks import TASKS
    from .sim.world import World

    link = PhoneLink(
        port=args.port,
        key=None if demo else load_key(renew=args.new_key),
        host_ip="127.0.0.1" if demo else args.host_ip,
        camera=args.phone_camera,
    )
    world = World(ROBOTS[args.robot], TASKS[args.task], args.seed)
    try:
        app = SimApp(link, world, args.dataset, scale=1.0 if demo else args.scale)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    try:
        link.start()
    except OSError as error:
        print(error, file=sys.stderr)
        return 1

    dashboard = f"http://localhost:{args.port}"
    phone = None
    try:
        if not args.no_browser:
            webbrowser.open(dashboard)
        if demo:
            from .demo import Operator, run
            from .fake_phone import FakePhone

            operator = Operator(world)
            phone = FakePhone(link.uri, operator.hand).start()
            results = run(app, phone, operator, args.episodes)
            print(f"{sum(results)} of {len(results)} attempts succeeded")
        else:
            segno.make(link.uri, error="m").terminal(compact=True)
            print(f"Scan with your phone, or open {dashboard}\nCtrl-C to stop.", flush=True)
            app.run()
    except KeyboardInterrupt:
        print()
    finally:
        if phone:
            phone.stop()
        app.close()
        link.stop()
    if app.recorder:
        while not app.recorder.saved.empty():
            app.episodes = app.recorder.saved.get() + 1
        print(f"{app.episodes} episodes in {args.dataset}")
        if app.recorder.error:
            print(f"Recording failed: {app.recorder.error}", file=sys.stderr)
            return 1
    if app.late_s > 2:
        print(f"The simulator fell {app.late_s:.0f} s behind real time; motion will have felt slow.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
