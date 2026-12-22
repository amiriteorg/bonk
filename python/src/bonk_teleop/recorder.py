"""Writes demonstrations as a LeRobotDataset v3.0, without needing lerobot or torch.

Each episode gets its own data, video and metadata files. v3 allows many episodes per file
but does not require it, and this way a crash can only ever lose the episode in progress.
`tests/test_lerobot_compat.py` reads the result back with the real library.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from queue import Queue

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger("bonk_teleop")

QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
INDEX_FEATURES = {
    "timestamp": "float32",
    "frame_index": "int64",
    "episode_index": "int64",
    "index": "int64",
    "task_index": "int64",
}
FILE = "chunk-{chunk_index:03d}/file-{file_index:03d}"
CHUNK = 1000


def vector(names: list[str]) -> dict:
    return {"dtype": "float32", "shape": [len(names)], "names": names}


def image(height: int, width: int) -> dict:
    return {"dtype": "video", "shape": [height, width, 3], "names": ["height", "width", "channels"]}


def _stats(x: np.ndarray) -> dict[str, np.ndarray]:
    """x is (n, d)."""
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
    return out | {name: np.quantile(x, q, axis=0) for name, q in QUANTILES.items()}


def _merge(a: dict, b: dict) -> dict:
    na, nb = a["count"][0], b["count"][0]
    w = nb / (na + nb)
    mean = a["mean"] * (1 - w) + b["mean"] * w
    var = (a["std"] ** 2 + (a["mean"] - mean) ** 2) * (1 - w) + (b["std"] ** 2 + (b["mean"] - mean) ** 2) * w
    out = {
        "min": np.minimum(a["min"], b["min"]),
        "max": np.maximum(a["max"], b["max"]),
        "mean": mean,
        "std": np.sqrt(var),
        "count": np.array([na + nb]),
    }
    # Same approximation LeRobot makes: quantiles are averaged, weighted by frame count.
    return out | {q: a[q] * (1 - w) + b[q] * w for q in QUANTILES}


class Video:
    """One camera of one episode."""

    def __init__(self, path: Path, height: int, width: int, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fps, self.n = path, fps, 0
        self._out = av.open(str(path), "w")
        # A keyframe every other frame keeps random access cheap, as LeRobot does.
        self._stream = self._out.add_stream(
            "libx264", rate=fps, options={"crf": "20", "preset": "veryfast", "g": "2", "bf": "0"}
        )
        codec = self._stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base = Fraction(1, fps)
        self._samples: list[np.ndarray] = []

    def add(self, rgb: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base = self.n, Fraction(1, self.fps)
        self._out.mux(self._stream.encode(frame))
        if self.n % 10 == 0:
            self._samples.append(rgb[::8, ::8].reshape(-1, 3))
        self.n += 1

    def finish(self) -> dict[str, np.ndarray]:
        self._out.mux(self._stream.encode(None))
        self._out.close()
        stats = _stats(np.concatenate(self._samples).astype(np.float64) / 255)
        return {k: np.array([self.n]) if k == "count" else v.reshape(3, 1, 1) for k, v in stats.items()}

    def abort(self) -> None:
        self._out.close()


@dataclass
class _Finished:
    """A video another process has written."""

    path: Path
    stats: dict[str, np.ndarray]

    def finish(self) -> dict[str, np.ndarray]:
        return self.stats

    def abort(self) -> None:
        self.path.unlink(missing_ok=True)


@dataclass
class _Episode:
    task: str
    rows: dict[str, list] = field(default_factory=dict)
    videos: dict[str, Video | _Finished] = field(default_factory=dict)
    n: int = 0


class DatasetWriter:
    """Synchronous writer. `Recorder` puts it on a thread."""

    def __init__(self, root: str | Path, fps: int, features: dict[str, dict], robot_type: str):
        self.root, self.fps = Path(root), fps
        self.features = {k: dict(v) for k, v in features.items()}
        self.video_keys = [k for k, v in features.items() if v["dtype"] == "video"]
        all_features = self.features | {
            k: {"dtype": t, "shape": [1], "names": None} for k, t in INDEX_FEATURES.items()
        }
        self.tasks: list[str] = []
        self.stats: dict[str, dict[str, np.ndarray]] = {}
        self._episode: _Episode | None = None
        self._tmp = self.root / ".recording"

        info_path = self.root / "meta/info.json"
        if info_path.exists():
            self.info = json.loads(info_path.read_text())
            strip = lambda fs: {k: {n: v[n] for n in ("dtype", "shape", "names")} for k, v in fs.items()}  # noqa: E731
            if (self.info["fps"], strip(self.info["features"])) != (fps, strip(all_features)):
                raise ValueError(f"{self.root} holds a dataset with different features or fps; choose another folder")
            self.tasks = pq.read_table(self.root / "meta/tasks.parquet").column("task").to_pylist()
            saved = json.loads((self.root / "meta/stats.json").read_text())
            self.stats = {k: {n: np.array(v) for n, v in s.items()} for k, s in saved.items()}
            shutil.rmtree(self._tmp, ignore_errors=True)  # left by a crash
        elif self.root.exists() and any(self.root.iterdir()):
            raise ValueError(f"{self.root} is not empty and is not a dataset; choose another folder")
        else:
            self.info = {
                "codebase_version": "v3.0",
                "fps": fps,
                "features": all_features,
                "total_episodes": 0,
                "total_frames": 0,
                "total_tasks": 0,
                "chunks_size": CHUNK,
                "data_files_size_in_mb": 100,
                "video_files_size_in_mb": 200,
                "data_path": f"data/{FILE}.parquet",
                "video_path": f"videos/{{video_key}}/{FILE}.mp4",
                "robot_type": robot_type,
                "splits": {},
            }

    @property
    def episodes(self) -> int:
        return self.info["total_episodes"]

    def begin(self, task: str) -> None:
        self.discard()
        self._episode = _Episode(task)

    def add(self, frame: dict[str, np.ndarray]) -> None:
        ep = self._episode
        if frame.keys() != self.features.keys():
            raise ValueError(f"frame keys differ from the dataset: {frame.keys() ^ self.features.keys()}")
        for key, value in frame.items():
            shape = tuple(self.features[key]["shape"])
            if np.shape(value) != shape:
                raise ValueError(f"{key} has shape {np.shape(value)}, expected {shape}")
            if key in self.video_keys:
                if key not in ep.videos:
                    ep.videos[key] = Video(self._tmp / f"{key}.mp4", shape[0], shape[1], self.fps)
                ep.videos[key].add(value)
            else:
                ep.rows.setdefault(key, []).append(np.asarray(value, np.float32))
        ep.n += 1

    def adopt(self, task: str, rows: dict[str, list], videos: dict[str, tuple[Path, dict]]) -> int:
        """Save an episode made elsewhere: `rows` as `add` would keep them, videos as (file, statistics)."""
        self.discard()
        if rows.keys() | videos.keys() != self.features.keys():
            raise ValueError(f"these features differ from the dataset: {(rows.keys() | videos.keys()) ^ self.features.keys()}")
        n = len(rows["action"])
        self._episode = _Episode(task, rows, {k: _Finished(*v) for k, v in videos.items()}, n)
        return self.save()

    def discard(self) -> None:
        if self._episode:
            for video in self._episode.videos.values():
                video.abort()
        self._episode = None
        shutil.rmtree(self._tmp, ignore_errors=True)

    def save(self) -> int:
        """Finish the episode and return its index."""
        ep, n = self._episode, self._episode.n
        if n == 0:
            raise ValueError("the episode has no frames")
        index, start = self.info["total_episodes"], self.info["total_frames"]
        if ep.task not in self.tasks:
            self.tasks.append(ep.task)
        where = {"chunk_index": index // CHUNK, "file_index": index % CHUNK}

        # LeRobot stores one-element features as scalars, not as lists of one.
        columns = {k: np.concatenate(v) if len(v[0]) == 1 else np.stack(v) for k, v in ep.rows.items()}
        columns["timestamp"] = (np.arange(n) / self.fps).astype(np.float32)
        columns["frame_index"] = np.arange(n)
        columns["episode_index"] = np.full(n, index)
        columns["index"] = np.arange(start, start + n)
        columns["task_index"] = np.full(n, self.tasks.index(ep.task))
        stats = {k: _stats(v.reshape(n, -1).astype(np.float64)) for k, v in columns.items()}
        for key, video in ep.videos.items():
            stats[key] = video.finish()

        # Videos and rows first, info.json last: until then readers do not see the episode.
        arrays = {
            k: pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1]) if v.ndim == 2 else pa.array(v)
            for k, v in columns.items()
        }
        self._write_table(pa.table(arrays), "data", where)
        row = {
            "episode_index": index,
            "tasks": [ep.task],
            "length": n,
            "data/chunk_index": where["chunk_index"],
            "data/file_index": where["file_index"],
            "dataset_from_index": start,
            "dataset_to_index": start + n,
        }
        for key in self.video_keys:
            path = self.root / self.info["video_path"].format(video_key=key, **where)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(ep.videos[key].path, path)
            row |= {f"videos/{key}/{k}": v for k, v in where.items()}
            row |= {f"videos/{key}/from_timestamp": 0.0, f"videos/{key}/to_timestamp": n / self.fps}
            if index == 0:
                h, w, _ = self.features[key]["shape"]
                self.info["features"][key]["info"] = {
                    "video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                    "video.fps": self.fps, "video.channels": 3, "has_audio": False, "is_depth_map": False,
                }  # fmt: skip
        row |= {f"stats/{k}/{name}": v.tolist() for k, s in stats.items() for name, v in s.items()}
        row |= {"meta/episodes/chunk_index": where["chunk_index"], "meta/episodes/file_index": where["file_index"]}
        self._write_table(pa.table({k: [v] for k, v in row.items()}), "meta/episodes", where)

        self.stats = {k: _merge(self.stats[k], s) for k, s in stats.items()} if self.stats else stats
        self._write_json("meta/stats.json", {k: {n_: v.tolist() for n_, v in s.items()} for k, s in self.stats.items()})
        self._write_tasks()
        self.info["total_episodes"], self.info["total_frames"] = index + 1, start + n
        self.info["total_tasks"], self.info["splits"] = len(self.tasks), {"train": f"0:{index + 1}"}
        self._write_json("meta/info.json", self.info)
        self._episode = None
        shutil.rmtree(self._tmp, ignore_errors=True)
        return index

    def _write_table(self, table: pa.Table, folder: str, where: dict) -> None:
        path = self.root / folder / (FILE.format(**where) + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, compression="snappy")

    def _write_tasks(self) -> None:
        # LeRobot reads this with pandas and expects the task text to be the index, which
        # pandas takes from this metadata.
        column = lambda name, kind, dtype: {  # noqa: E731
            "name": name, "field_name": name, "pandas_type": kind, "numpy_type": dtype, "metadata": None,
        }  # fmt: skip
        pandas = {
            "index_columns": ["task"],
            "column_indexes": [],
            "columns": [column("task_index", "int64", "int64"), column("task", "unicode", "object")],
        }
        table = pa.table({"task_index": pa.array(range(len(self.tasks)), pa.int64()), "task": self.tasks})
        pq.write_table(table.replace_schema_metadata({"pandas": json.dumps(pandas)}), self.root / "meta/tasks.parquet")

    def _write_json(self, name: str, value: dict) -> None:
        path = self.root / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(path)


class Recorder:
    """Encodes on its own thread so the control loop never waits for video.

    `camera(at)` returns the phone camera frame nearest to a host time. A tick is held back
    until a frame at least that new has arrived, so the match is the true nearest one and not
    just the newest at the time.
    """

    CAMERA_WAIT_S = 0.5

    def __init__(self, writer: DatasetWriter, link=None, camera_key: str | None = None, offset_key: str | None = None):
        self.writer, self._link, self._camera_key, self._offset_key = writer, link, camera_key, offset_key
        self.recording = False
        self.frames = 0
        self.saved: Queue[int] = Queue()
        self.error: Exception | None = None
        self._queue: Queue = Queue(maxsize=300)
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def begin(self, task: str) -> None:
        self.recording, self.frames = True, 0
        self._put("begin", task)

    def add(self, frame: dict[str, np.ndarray], at: float) -> None:
        self.frames += 1
        self._put("add", frame, at)

    def save(self, then: Callable[[int], None] | None = None) -> None:
        """`then` is called with the episode's index once it is on disk, on the recorder's thread."""
        self.recording = False
        self._put("save", then)

    def discard(self) -> None:
        self.recording = False
        self._put("discard")

    def close(self) -> None:
        """Drop any unsaved episode and wait for the files to be complete."""
        self._put("discard")
        self._put("stop")
        self._thread.join()

    def _put(self, *item) -> None:
        if self.error:
            raise RuntimeError("recording failed") from self.error
        self._queue.put(item)

    def _run(self) -> None:
        while True:
            op, *args = self._queue.get()
            if op == "stop":
                return
            if self.error:
                continue  # keep draining so the control loop does not block
            try:
                if op == "begin":
                    self.writer.begin(*args)
                elif op == "add":
                    frame, at = args
                    if self._camera_key:
                        frame |= self._camera_at(at)
                    self.writer.add(frame)
                elif op == "save":
                    index = self.writer.save()
                    if args[0]:
                        args[0](index)
                    self.saved.put(index)
                elif op == "discard":
                    self.writer.discard()
            except Exception as error:
                log.exception("recording failed")
                self.error = error

    def _camera_at(self, at: float) -> dict[str, np.ndarray]:
        while self._link.newest_camera_time() < at and time.monotonic() < at + self.CAMERA_WAIT_S:
            time.sleep(0.005)
        captured, rgb = self._link.camera_frame(at)
        return {self._camera_key: rgb, self._offset_key: np.array([captured - at], np.float32)}
