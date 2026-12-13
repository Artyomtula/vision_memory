import os
import sqlite3
import sys
from contextlib import closing
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2

from .memory import init_db, remember
from .tracker import Tracker


def draw(frame, tracks, seconds):
    h, w = frame.shape[:2]
    for track in tracks:
        detection = track.detection
        left, top, right, bottom = detection.box
        x, y = int(left * w), int(top * h)
        color = (173, 235, 62)
        cv2.rectangle(frame, (x, y), (int(right * w), int(bottom * h)), color, 2)
        text = f"#{track.id} {detection.label} {detection.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = max(0, min(x, w - tw - 12))
        y = max(th + 12, y)
        cv2.rectangle(frame, (x, y - th - 12), (x + tw + 12, y), color, -1)
        cv2.putText(frame, text, (x + 6, y - 6), 0, 0.6, (24, 27, 24), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, h - 32), (140, h), (30, 30, 30), -1)
    cv2.putText(
        frame, f"{seconds:.2f} s", (10, h - 10), 0, 0.55, (245, 245, 245), 1, cv2.LINE_AA
    )


def analyze(source: Path, folder: Path, detect, show=False, stride=1):
    if show and sys.platform == "linux" and not os.getenv("DISPLAY"):
        raise ValueError("Нет графического дисплея. Запусти без --show.")
    video = cv2.VideoCapture(str(source))
    writer = None
    try:
        ok, frame = video.read()
        fps = video.get(cv2.CAP_PROP_FPS)
        if not ok or not isfinite(fps) or fps <= 0:
            raise ValueError(f"Не удалось прочитать видео или определить FPS: {source}")
        output_fps = fps / stride
        folder.mkdir(parents=True, exist_ok=False)
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(folder / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (w, h)
        )
        if not writer.isOpened():
            raise ValueError("Не удалось открыть MP4 для записи.")
        tracker = Tracker()
        start = perf_counter()
        count = 0
        with closing(sqlite3.connect(folder / "memory.sqlite")) as db:
            init_db(db)
            while ok:
                seconds = count / output_fps
                visible, events = tracker.update(detect(frame), count, seconds)
                remember(db, visible, events)
                for event in events:
                    print(f"{seconds:7.2f} s  {event.kind:12} {event.label} #{event.track_id}")
                draw(frame, visible, seconds)
                writer.write(frame)
                count += 1
                if count % 100 == 0:
                    db.commit()
                if show:
                    cv2.imshow("Vision Memory", frame)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                for _ in range(stride - 1):
                    if not video.grab():
                        break
                ok, frame = video.read()
            db.commit()
    finally:
        video.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    speed = count / (perf_counter() - start)
    print(f"{count} кадров • обработка {speed:.1f} FPS • видео {fps:.2f} FPS • шаг {stride}")
    print(f"Скорость относительно воспроизведения: {speed / output_fps:.2f}×")
    print(f"Результаты: {folder}")
    return count
