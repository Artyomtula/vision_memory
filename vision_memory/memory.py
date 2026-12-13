"""Each run has its own SQLite database and annotated video."""

import sqlite3
from pathlib import Path

import cv2


def init_db(db: sqlite3.Connection):
    db.executescript("""
        CREATE TABLE objects (
            id INTEGER PRIMARY KEY, label TEXT, frame INTEGER, last_seen REAL,
            x REAL, y REAL, confidence REAL
        );
        CREATE TABLE events (
            kind TEXT, track_id INTEGER, label TEXT, time REAL, x REAL, y REAL
        );
    """)


def remember(db, visible, events):
    db.executemany(
        "INSERT OR REPLACE INTO objects VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                t.id,
                t.detection.label,
                t.last_frame,
                t.last_seen,
                *t.detection.center,
                t.detection.confidence,
            )
            for t in visible
        ],
    )
    db.executemany(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)",
        [(e.kind, e.track_id, e.label, e.time, *e.center) for e in events],
    )


def location(x: float, y: float) -> str:
    horizontal = ("слева", "по центру", "справа")[min(int(x * 3), 2)]
    vertical = ("верхняя", "средняя", "нижняя")[min(int(y * 3), 2)]
    return f"{horizontal}, {vertical} треть кадра"


def find(folder: Path, label: str, track_id: int | None = None):
    path = folder / "memory.sqlite"
    if not path.is_file():
        raise ValueError(f"Нет базы {path}. Сначала обработай видео.")
    db = sqlite3.connect(path)
    try:
        row = db.execute(
            """SELECT id, frame, last_seen, x, y FROM objects
               WHERE label = ? AND (? IS NULL OR id = ?)
               ORDER BY last_seen DESC, id LIMIT 1""",
            (label, track_id, track_id),
        ).fetchone()
    finally:
        db.close()

    if row is None:
        print(f"Нет наблюдений для {label}.")
        return None
    object_id, frame, seconds, x, y = row
    print(f"{label} #{object_id} — последний раз в {seconds:.2f} с, {location(x, y)}.")
    video = cv2.VideoCapture(str(folder / "annotated.mp4"))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = video.read()
        target = folder / f"last-{object_id}.jpg"
        if not ok or not cv2.imwrite(str(target), image):
            raise ValueError("Не удалось извлечь кадр из annotated.mp4.")
        print(target)
        return target
    finally:
        video.release()
