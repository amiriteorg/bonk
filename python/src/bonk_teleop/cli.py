from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

LAB = Path.home() / "bonk-lab"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bonk-teleop", description="Drive simulated arms with your phone, record them, teach them.")
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (
        ("lab", "every robot, task and control mode, to switch between while it runs"),
        ("sim", "drive one simulated arm, and record one dataset"),
        ("demo", "watch a scripted phone do the task, no phone needed"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--robot", default="panda", help="a name from `bonk-teleop robots`, or your own arm's MJCF file")
        s.add_argument("--task", default="cube", help="a name from `bonk-teleop robots`, or with --room a thing in it")
        s.add_argument("--room", type=Path, metavar="FILE.bonk", help="put the table in a room scanned with Bonk, and pick up the things in it")
        s.add_argument("--seed", type=int, help="make the object placement repeatable")
        s.add_argument("--port", type=int, default=8765)
        s.add_argument("--phone-camera", action="store_true", help="also record the phone's own camera")
        s.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
        if name == "lab":
            s.add_argument("--library", type=Path, default=LAB, metavar="DIR", help=f"where datasets go (default {LAB})")
        else:
            s.add_argument("--dataset", type=Path, metavar="DIR", help="record episodes here as a LeRobotDataset v3.0")
        if name == "demo":
            s.add_argument("--episodes", type=int, default=3)
        else:
            s.add_argument("--policy", type=Path, metavar="DIR", help="a policy from `bonk-teleop train`, to run and correct")
            s.add_argument("--scale", type=float, default=1.0, help="robot metres per phone metre (default 1)")
            s.add_argument("--host-ip", help="address to put in the QR code, if the guess is wrong")
            s.add_argument("--new-key", action="store_true", help="unpair every phone")
    sub.add_parser("robots", help="list the robots and tasks, and which go together")

    s = sub.add_parser("multiply", help="turn a few recordings into many, by replaying them on new layouts")
    s.add_argument("source", type=Path, help="a dataset recorded here")
    s.add_argument("target", type=Path, help="where to put the new one")
    s.add_argument("--count", type=int, default=50, help="how many episodes to make (default 50)")
    s.add_argument("--robot", help="another robot than the one it was recorded with, or your own arm's .xml file")
    s.add_argument("--room", type=Path, metavar="FILE.bonk", help="the scan it was recorded in, or another")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--jobs", type=int, default=0, help="processes to use (default: half the processor cores)")
    s.add_argument("--push", action="store_true", help="shove the arm and start from missed grasps now and then, so that a policy learns to recover")

    s = sub.add_parser("train", help="train a policy on a dataset (needs LeRobot)")
    s.add_argument("dataset", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--steps", type=int, default=20_000)
    s = sub.add_parser("eval", help="count how often a policy succeeds")
    s.add_argument("policy", type=Path, help="a folder from `train`, or a dataset to replay (`Your demonstrations`)")
    s.add_argument("--robot", help="default: what it was made with")
    s.add_argument("--task")
    s.add_argument("--room", type=Path, metavar="FILE.bonk", help="the scan it was trained in")
    s.add_argument("--episodes", type=int, default=50)
    s.add_argument("--seed", type=int, default=10_000, help="of the first layout; training used others")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    try:
        if args.command == "robots":
            return _robots()
        if args.command == "multiply":
            from .multiply import multiply

            made, tried = multiply(args.source, args.target, args.count, args.robot, args.seed, args.jobs, args.push, args.room)
            print(f"{made} episodes in {args.target}. {made} of {tried} replays did the task; the rest were thrown away.")
            return 0 if made else 1
        if args.command == "train":
            from .learn import train

            train(args.dataset, args.output, args.steps)
            return 0
        if args.command == "eval":
            from .learn import evaluate

            done = evaluate(args.policy, args.robot, args.task, args.episodes, args.seed, args.room)
            print(f"{done} of {args.episodes} succeeded")
            return 0
        return _drive(args)
    except (ValueError, OSError, ImportError) as error:
        print(error, file=sys.stderr)
        return 1


def _robots() -> int:
    from .sim.robots import ROBOTS, tested
    from .sim.tasks import TASKS

    print("Out of 4 tries by a scripted phone with fresh layouts:\n")
    print(f"{'':22}" + "".join(f"{t:>9}" for t in TASKS))
    for name, robot in ROBOTS.items():
        print(f"{name:8}{robot.title[:13]:14}" + "".join(f"{tested(name, t) or '-':>9}" for t in TASKS))
    print("\n- means it was tried and did not work: the arm is too small or bends the wrong way.")
    return 0


def _drive(args) -> int:
    # MuJoCo is slow to import; fail on bad arguments first.
    import segno

    from .app import SimApp
    from .link import PhoneLink, load_key
    from .sim.robots import ROBOTS, find, tested
    from .sim.room import enter
    from .sim.tasks import TASKS
    from .sim.things import fit
    from .sim.world import World

    demo, lab = args.command == "demo", args.command == "lab"
    if args.robot.endswith(".xml"):
        print("Working out how your arm moves...", flush=True)
    args.robot = find(args.robot).name
    room = enter(args.room)
    if args.task not in TASKS:
        raise ValueError(f"No task called {args.task!r}. There are: {', '.join(TASKS)}")
    if not demo and args.policy and not (args.policy / "config.json").exists():
        raise ValueError(f"{args.policy} is not a trained policy")
    if demo and tested(args.robot, args.task) == 0:
        raise ValueError(f"The scripted operator cannot do {args.task!r} with this arm. See `bonk-teleop robots`.")

    link = PhoneLink(
        port=args.port,
        key=None if demo else load_key(renew=args.new_key),
        host_ip="127.0.0.1" if demo else args.host_ip,
        camera=args.phone_camera,
    )
    build = lambda robot, task: World(ROBOTS[robot], TASKS[task], args.seed, room=room)  # noqa: E731
    library = args.library.expanduser() if lab else None
    dataset = library / f"{args.robot}-{args.task}" if lab else args.dataset
    app = SimApp(link, build(args.robot, args.task), dataset, 1.0 if demo else args.scale, library, build)
    app.trained = None if demo else args.policy
    link.catalog = {
        "robots": [{"name": r.name, "title": r.title, "joints": len(r.joints)} for r in ROBOTS.values()],
        "tasks": [{"name": t.name, "prompt": t.prompt, "arms": t.arms} for t in TASKS.values()],
        "tested": {r: {t: n for t in TASKS if (n := tested(r, t)) is not None} for r in ROBOTS},
        "misfits": {r.name: [t.name for t in TASKS.values() if t.needs_room and not fit(t.thing, r)] for r in ROBOTS.values()},
        "modes": modes(),
        "room": room.name if room else "",
    }
    link.start()

    dashboard = f"http://localhost:{args.port}"
    phone = None
    try:
        if not args.no_browser:
            webbrowser.open(dashboard)
        if demo:
            from .demo import perform

            results, phone = perform(app, args.episodes)
            print(f"{sum(results)} of {len(results)} attempts succeeded")
        else:
            segno.make(link.uri, error="m").terminal(compact=True)
            print(f"Scan with your phone, or drive with the keyboard at {dashboard}\nCtrl-C to stop.", flush=True)
            app.run()
    except KeyboardInterrupt:
        print()
    finally:
        recorded = app.recorder
        if phone:
            phone.stop()
        app.close()
        link.stop()
    if recorded:
        print(f"{app.episodes} episodes in {app.dataset}")
        if recorded.error:
            print(f"Recording failed: {recorded.error}", file=sys.stderr)
            return 1
    if app.late_s > 2:
        print(f"The simulator fell {app.late_s:.0f} s behind real time; motion will have felt slow.", file=sys.stderr)
    return 0


def modes() -> list[dict]:
    from .modes import MODES

    return [{"name": m.name, "title": m.title, "about": m.about} for m in MODES.values()]


if __name__ == "__main__":
    raise SystemExit(main())
