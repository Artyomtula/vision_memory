import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_memory.demo import make_demo
from vision_memory.detector import Detector
from vision_memory.memory import find
from vision_memory.tracker import Detection
from vision_memory.video import analyze


@pytest.mark.parametrize("stride", [1, 2])
def test_video_and_last_seen(tmp_path, stride):
    source = tmp_path / "input.mov"
    folder = tmp_path / "results"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(14):
        writer.write(np.full((180, 320, 3), 210 if i < 5 else 0, np.uint8))
    writer.release()

    def detect(frame):
        if frame.mean() > 100:
            return [Detection("cup", 0.8, (0.1, 0.2, 0.3, 0.5))]
        return []

    assert analyze(source, folder, detect, stride=stride) == 14 // stride
    with closing(sqlite3.connect(folder / "memory.sqlite")) as db:
        assert db.execute("SELECT frame, last_seen FROM objects").fetchall() == [
            (4 // stride, 0.4)
        ]
        assert db.execute("SELECT kind FROM events ORDER BY rowid").fetchall() == [
            ("APPEARED",),
            ("DISAPPEARED",),
        ]
    snapshot = find(folder, "cup", 1)
    assert cv2.imread(str(snapshot))[90, 220].mean() > 180
    assert find(folder, "cup", 2) is None
    assert find(folder, "bottle") is None
    with pytest.raises(FileExistsError):
        analyze(source, folder, detect)


def test_invalid_video_leaves_no_results(tmp_path):
    source = tmp_path / "broken.mov"
    source.write_bytes(b"broken")
    with pytest.raises(ValueError):
        analyze(source, tmp_path / "results", None)
    assert not (tmp_path / "results").exists()


@pytest.mark.skipif(not Path("yolo26n.pt").is_file(), reason="Run --demo to download weights")
def test_real_yolo_on_demo(tmp_path):
    folder = tmp_path / "results"
    assert analyze(make_demo(tmp_path), folder, Detector("cpu", 640, 0.25)) == 75
    with closing(sqlite3.connect(folder / "memory.sqlite")) as db:
        events = db.execute(
            "SELECT kind, track_id FROM events WHERE label='cup' ORDER BY rowid"
        ).fetchall()
        assert events == [("APPEARED", 1), ("MOVED", 1), ("DISAPPEARED", 1)]
        x, last_seen = db.execute("SELECT x, last_seen FROM objects WHERE id=1").fetchone()
        assert x > 2 / 3 and 3.4 <= last_seen <= 3.6
    assert find(folder, "cup").is_file()
