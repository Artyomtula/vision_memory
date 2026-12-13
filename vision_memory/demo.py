"""Generate a small, repeatable tracking test from a CC0 photograph."""

from pathlib import Path

import cv2
import numpy as np


def make_demo(folder: Path) -> Path:
    photo = cv2.imread(str(Path(__file__).resolve().parents[1] / "examples" / "coffee.png"))
    if photo is None:
        raise ValueError("Не найдена тестовая фотография examples/coffee.png.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "demo.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1080, 480))
    if not video.isOpened():
        raise ValueError("Не удалось создать деморолик.")
    try:
        for i in range(75):
            frame = np.full((480, 1080, 3), 28, np.uint8)
            if 6 <= i < 55:
                x = max(0, min(480, 20 * (i - 15)))
                frame[40:440, x : x + 600] = photo
            video.write(frame)
    finally:
        video.release()
    return path
