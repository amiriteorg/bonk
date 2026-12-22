"""Reads our files with the real LeRobot. It is a 1 GB install, so it is not a dev dependency:

    uv run --with 'lerobot[dataset]==0.7.1' pytest tests/test_lerobot_compat.py
"""

import numpy as np
import pytest

pytest.importorskip("lerobot")

import torch  # noqa: E402
from bonk_teleop.recorder import DatasetWriter, image, vector  # noqa: E402
from lerobot.datasets import LeRobotDataset  # noqa: E402
from lerobot.utils.feature_utils import dataset_to_policy_features  # noqa: E402

FPS = 30
FEATURES = {
    "observation.state": vector(["a", "b"]),
    "action": vector(["a", "b"]),
    "observation.images.front": image(96, 128),
    "teleop.clutch": vector(["clutch"]),
}


def frame(ep, i):
    return {
        "observation.state": np.array([ep, i], np.float32),
        "action": np.array([i, ep], np.float32),
        "observation.images.front": np.full((96, 128, 3), 40 + 60 * ep + i, np.uint8),
        "teleop.clutch": np.ones(1, np.float32),
    }


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("d") / "ds"
    lengths = [40, 25, 33]
    for ep, n in enumerate(lengths):  # reopened each time, as separate sessions would
        w = DatasetWriter(root, FPS, FEATURES, "panda")
        w.begin(["pour", "fold"][ep % 2])
        for i in range(n):
            w.add(frame(ep, i))
        w.save()
    return root, lengths


def test_every_frame_reads_back(dataset):
    root, lengths = dataset
    ds = LeRobotDataset("local/test", root=root)
    assert (ds.num_episodes, ds.num_frames, ds.fps) == (3, sum(lengths), FPS)
    k = 0
    for ep, n in enumerate(lengths):
        for i in range(n):
            item = ds[k]
            assert (int(item["episode_index"]), int(item["frame_index"]), int(item["index"])) == (ep, i, k)
            assert item["task"] == ["pour", "fold"][ep % 2]
            assert item["observation.state"].tolist() == [ep, i]
            img = item["observation.images.front"]
            assert img.shape == (3, 96, 128)
            assert abs(float(img.mean()) * 255 - (40 + 60 * ep + i)) < 2  # the right picture, not a neighbour's
            k += 1


def test_training_view(dataset):
    root, _ = dataset
    window = {"action": [0, 1 / FPS, 2 / FPS], "observation.images.front": [-1 / FPS, 0]}
    ds = LeRobotDataset("local/test", root=root, delta_timestamps=window)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)))
    assert batch["action"].shape == (8, 3, 2) and batch["observation.images.front"].shape == (8, 2, 3, 96, 128)
    assert LeRobotDataset("local/test", root=root, episodes=[1]).num_frames == 25
    # Policies see the state, action and cameras, and not the operator's raw input.
    policy = dataset_to_policy_features(ds.meta.features)
    assert set(policy) == {"observation.state", "action", "observation.images.front"}
    stats = ds.meta.stats["observation.images.front"]
    assert stats["mean"].shape == (3, 1, 1) and set(stats) >= {"min", "max", "mean", "std", "count", "q01", "q99"}


def test_lerobot_can_keep_recording(dataset, tmp_path):
    import shutil

    root = shutil.copytree(dataset[0], tmp_path / "copy")
    ds = LeRobotDataset.resume("local/test", root=root)
    for i in range(5):
        ds.add_frame(frame(0, i) | {"task": "pour"})
    ds.save_episode()
    ds.finalize()
    assert LeRobotDataset("local/test", root=root).num_episodes == 4


def test_a_policy_trains_saves_and_runs(dataset, tmp_path):
    """Two steps, to show that the parts fit. docs/LAB.md has the results of a real training."""
    from bonk_teleop.learn import load, train

    root, _ = dataset
    train(root, tmp_path / "policy", steps=2, batch=4)
    act, reset = load(tmp_path / "policy")
    reset()
    action = act(np.array([1.0, 2.0]), {"observation.images.front": np.zeros((480, 640, 3), np.uint8)})
    assert action.shape == (2,) and np.isfinite(action).all()
    with pytest.raises(ValueError, match="also wants"):
        act(np.zeros(2), {})
