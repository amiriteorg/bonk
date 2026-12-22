"""Trains a policy on recordings and counts how often it works. Needs LeRobot and torch, which
are too large to install for everyone: `pip install 'lerobot[dataset]==0.7.1'` (Python 3.12 or later).

The policy is LeRobot's ACT (Zhao et al., 2023) and is saved as an ordinary LeRobot checkpoint, so
it can also be loaded, trained further or shared with LeRobot's own tools. The training loop is
ours only because it keeps small pictures in memory, which suits one laptop: LeRobot's decodes
full-size video for every sample.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .demos import FPS, Demo

HEIGHT, WIDTH = 144, 192
CHUNK, RUN = 60, 20  # frames predicted at a time, and used before looking again
NOTE = "bonk.json"


def _torch():
    try:
        import lerobot  # noqa: F401
        import torch
    except ImportError as error:
        raise ImportError("This needs LeRobot, about 1 GB: pip install 'lerobot[dataset]==0.7.1' (Python 3.12 or later)") from error
    return torch, "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _shrink(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BOX))


def _read(root: Path) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    """The dataset's description, its columns with the pictures small, and where each frame's episode ends."""
    info = json.loads((root / "meta/info.json").read_text())
    table = pq.read_table(root / "data", columns=["observation.state", "action", "episode_index", "index"]).sort_by("index")
    episode = table["episode_index"].to_numpy()
    out = {k: np.array(table[k].to_pylist(), np.float32) for k in ("observation.state", "action")}
    cameras = (k for k, v in info["features"].items() if v["dtype"] == "video" and k.startswith("observation."))
    keys = [k for k in cameras if k != "observation.images.phone"]  # nobody holds a phone for a policy
    starts = np.flatnonzero(np.diff(episode, prepend=-1))
    ends = np.append(starts[1:], len(episode))
    for key in keys:
        out[key] = np.zeros((len(episode), HEIGHT, WIDTH, 3), np.uint8)

    def decode(job: tuple[str, int]) -> None:
        key, e = job
        path = root / info["video_path"].format(video_key=key, chunk_index=e // info["chunks_size"], file_index=e % info["chunks_size"])
        with av.open(str(path)) as video:
            for i, frame in enumerate(video.decode(video=0)):
                out[key][starts[e] + i] = _shrink(frame.to_ndarray(format="rgb24"), HEIGHT, WIDTH)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(decode, [(k, e) for k in keys for e in range(len(starts))]))
    return info, out, ends[episode]


def train(dataset: Path, output: Path, steps: int = 20_000, batch: int = 32, seed: int = 0) -> None:
    torch, device = _torch()
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if not (dataset / "meta/info.json").exists():
        raise ValueError(f"{dataset} is not a dataset")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; choose another folder")
    print("Reading the recordings...", flush=True)
    info, data, ends = _read(dataset)
    cameras = [k for k in data if k.startswith("observation.images.")]
    n = len(ends)
    dim = data["action"].shape[1]
    torch.manual_seed(seed)
    config = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (dim,)),
            **{k: PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH)) for k in cameras},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (dim,))},
        chunk_size=CHUNK, n_action_steps=RUN, device=device, push_to_hub=False,
        optimizer_lr=1e-4, optimizer_lr_backbone=1e-5,
    )  # fmt: skip
    stats = {}
    for key in ("observation.state", "action"):
        # Joints that hardly move would otherwise blow small errors up.
        stats[key] = {"mean": data[key].mean(0), "std": np.maximum(data[key].std(0), 0.02)}
    for key in cameras:  # what the backbone was trained with
        stats[key] = {
            "mean": np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1),
            "std": np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1),
        }
    before, after = make_pre_post_processors(config, dataset_stats=stats)
    policy = ACTPolicy(config).to(device).train()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=config.optimizer_lr, weight_decay=config.optimizer_weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(i / steps, 1))))
    )
    rng, began, losses = np.random.default_rng(seed), time.time(), []

    def sample() -> dict:
        i = rng.integers(0, n, batch)
        ahead = i[:, None] + np.arange(CHUNK)
        last = ends[i][:, None] - 1
        item = {
            "observation.state": torch.from_numpy(data["observation.state"][i] + rng.normal(0, 0.005, (batch, dim)).astype(np.float32)),
            "action": torch.from_numpy(data["action"][np.minimum(ahead, last)]),
            "action_is_pad": torch.from_numpy(ahead > last),
        }
        for key in cameras:
            dy, dx = rng.integers(-5, 6, 2)
            picture = np.roll(data[key][i], (dy, dx), (1, 2)).transpose(0, 3, 1, 2)
            light = torch.from_numpy(rng.uniform(0.85, 1.15, (batch, 1, 1, 1)).astype(np.float32))
            item[key] = (torch.from_numpy(np.ascontiguousarray(picture)).float() / 255 * light).clamp(0, 1)
        return item

    with ThreadPoolExecutor(1) as pool:  # prepare the next batch while this one is learned from
        following = pool.submit(sample)
        for step in range(1, steps + 1):
            item, following = following.result(), pool.submit(sample)
            pad = item.pop("action_is_pad").to(device)
            loss, _ = policy.forward(before(item) | {"action_is_pad": pad})
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            schedule.step()
            if step % 100 == 0 or step == steps:
                losses.append(loss.item())
                left = (time.time() - began) / step * (steps - step)
                print(f"\rstep {step} of {steps}, loss {np.mean(losses[-10:]):.3f}, {left / 60:.0f} min left   ", end="", flush=True)
    print()
    output.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(output)
    before.save_pretrained(output)
    after.save_pretrained(output)
    demos = Demo.all(dataset)
    (output / NOTE).write_text(
        json.dumps(
            {
                "robot": info["robot_type"], "task": demos[0].task if demos else "", "episodes": info["total_episodes"],
                "steps": steps, "minutes": round((time.time() - began) / 60, 1),
            }, indent=1,
        )
    )  # fmt: skip


def load(folder: Path) -> tuple[Callable, Callable]:
    """(state, pictures) -> action, and a function to call at the start of each attempt. Any
    LeRobot policy with these inputs will do."""
    torch, device = _torch()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(folder)
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(folder, config=config).to(device).eval()
    before, after = make_pre_post_processors(
        config, pretrained_path=str(folder), preprocessor_overrides={"device_processor": {"device": device}}
    )
    shapes = {k: v.shape for k, v in config.image_features.items()}

    @torch.inference_mode()
    def act(state: np.ndarray, pictures: dict[str, np.ndarray]) -> np.ndarray:
        if missing := shapes.keys() - pictures.keys():
            raise ValueError(f"this policy also wants {', '.join(missing)}")
        item = {"observation.state": torch.from_numpy(np.asarray(state, np.float32))[None]}
        for key, (_, height, width) in shapes.items():
            small = _shrink(pictures[key], height, width).transpose(2, 0, 1)
            item[key] = torch.from_numpy(np.ascontiguousarray(small)).float()[None] / 255
        return after(policy.select_action(before(item)))[0].cpu().numpy().astype(float)

    return act, policy.reset


def evaluate(folder: Path, robot: str | None, task: str | None, episodes: int, seed: int, room: Path | None = None) -> int:
    """How many of `episodes` fresh layouts end in success. `folder` is a policy or a dataset."""
    from .app import cameras
    from .policies import Learned, Taught
    from .sim.robots import find
    from .sim.room import enter
    from .sim.tasks import TASKS
    from .sim.world import World

    if (folder / NOTE).exists():
        note = json.loads((folder / NOTE).read_text())
        policy, seconds = Learned.load(folder), 25.0
        robot, task = robot or note["robot"], task or note["task"]
    else:
        demos = Demo.all(folder)
        if not demos:
            raise ValueError(f"{folder} is neither a policy nor a dataset recorded here")
        policy = Taught(demos)
        robot, task = robot or demos[0].robot, task or demos[0].task
        seconds = 2.5 * max(map(len, demos)) / FPS
    scan = enter(room)
    if task not in TASKS:
        raise ValueError(f"No task called {task!r}. There are: {', '.join(TASKS)}. If it is about something in a scan, add --room.")
    world = World(find(robot), TASKS[task], room=scan)
    views, done = cameras(world), 0
    for k in range(episodes):
        world.rng = np.random.default_rng(seed + k)
        world.reset()
        policy.begin(world)
        for i in range(int(seconds / world.CONTROL_DT)):
            if i % 4 == 0:
                if world.progress() >= 1:
                    break
                if policy.cameras:
                    policy.observe(world.state(), {key: world.render(c) for key, c in views.items()})
            policy.step(world)
        done += world.progress() >= 1
        print(f"\r{done} of {k + 1}", end="", flush=True)
    print()
    world.close()
    return done
