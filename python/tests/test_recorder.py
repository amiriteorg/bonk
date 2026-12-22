import json

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from bonk_teleop.recorder import DatasetWriter, image, vector

FEATURES = {"observation.state": vector(["a", "b"]), "action": vector(["a", "b"]), "observation.images.front": image(64, 96)}


def frame(i, level=100):
    return {
        "observation.state": np.array([i, -i], np.float32),
        "action": np.array([i + 1, 0], np.float32),
        "observation.images.front": np.full((64, 96, 3), level, np.uint8),
    }


def record(writer, n, task="t", level=100):
    writer.begin(task)
    for i in range(n):
        writer.add(frame(i, level))
    return writer.save()


def test_layout_and_indices(tmp_path):
    root = tmp_path / "d"
    w = DatasetWriter(root, 30, FEATURES, "panda")
    assert [record(w, 10, "one"), record(w, 7, "two"), record(w, 5, "one")] == [0, 1, 2]
    info = json.loads((root / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (3, 22, 2)
    rows = pq.read_table(root / "data").to_pydict()
    assert rows["index"] == list(range(22))
    assert rows["episode_index"] == [0] * 10 + [1] * 7 + [2] * 5
    assert rows["task_index"] == [0] * 10 + [1] * 7 + [0] * 5
    assert rows["timestamp"][9] == pytest.approx(0.3)
    with av.open(str(root / "videos/observation.images.front/chunk-000/file-001.mp4")) as v:
        assert sum(1 for _ in v.decode(video=0)) == 7
    assert not (root / ".recording").exists()


def test_dataset_stats_match_the_raw_data(tmp_path):
    w = DatasetWriter(tmp_path / "d", 30, FEATURES, "panda")
    record(w, 10)
    record(w, 30)
    x = np.concatenate([np.arange(10), np.arange(30)])
    s = json.loads((tmp_path / "d/meta/stats.json").read_text())
    got = s["observation.state"]
    assert (got["min"][0], got["max"][0], got["count"][0]) == (0, 29, 40)
    assert got["mean"][0] == pytest.approx(x.mean()) and got["std"][0] == pytest.approx(x.std())
    img = s["observation.images.front"]
    assert np.shape(img["mean"]) == (3, 1, 1) and img["mean"][0][0][0] == pytest.approx(100 / 255, abs=0.01)


def test_resume_discard_and_crash(tmp_path):
    root = tmp_path / "d"
    w = DatasetWriter(root, 30, FEATURES, "panda")
    record(w, 5, "one")
    w.begin("one")
    w.add(frame(0))
    w.discard()
    w.begin("one")
    w.add(frame(0))  # crash here: never saved
    del w
    w = DatasetWriter(root, 30, FEATURES, "panda")
    assert w.episodes == 1 and record(w, 4, "two") == 1
    assert json.loads((root / "meta/info.json").read_text())["total_frames"] == 9
    assert pq.read_table(root / "data").num_rows == 9


def test_refuses_to_mix_or_overwrite(tmp_path):
    record(DatasetWriter(tmp_path / "d", 30, FEATURES, "panda"), 3)
    with pytest.raises(ValueError, match="different features"):
        DatasetWriter(tmp_path / "d", 30, FEATURES | {"action": vector(["a"])}, "panda")
    (tmp_path / "x").mkdir()
    (tmp_path / "x/thesis.txt").write_text("precious")
    with pytest.raises(ValueError, match="not a dataset"):
        DatasetWriter(tmp_path / "x", 30, FEATURES, "panda")


def test_rejects_wrong_shapes(tmp_path):
    w = DatasetWriter(tmp_path / "d", 30, FEATURES, "panda")
    w.begin("t")
    with pytest.raises(ValueError, match="action"):
        w.add(frame(0) | {"action": np.zeros(3)})
