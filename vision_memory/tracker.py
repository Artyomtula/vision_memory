"""Small fixed-camera tracker. Coordinates are fractions of the frame."""

from dataclasses import dataclass
from math import dist

Point = tuple[float, float]
MAX_STEP = 0.15
LOST_AFTER = 0.6
MOVE_DISTANCE = 0.08
STILL_RADIUS = 0.02
STILL_TIME = 0.2


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Track:
    id: int
    detection: Detection
    last_frame: int
    last_seen: float
    anchor: Point
    still_since: float
    still_center: Point
    confirmed: bool = False

    def observe(self, detection: Detection, frame: int, now: float) -> str | None:
        self.detection = detection
        self.last_frame = frame
        self.last_seen = now
        center = detection.center
        if not self.confirmed:
            self.confirmed = True
            self.anchor = center
            return "APPEARED"

        # Wait for the object to settle, so sliding it produces a single event.
        if dist(center, self.still_center) > STILL_RADIUS:
            self.still_center = center
            self.still_since = now
        if now - self.still_since >= STILL_TIME and dist(center, self.anchor) >= MOVE_DISTANCE:
            self.anchor = center
            return "MOVED"
        return None


@dataclass(frozen=True)
class Event:
    kind: str
    track_id: int
    label: str
    time: float
    center: Point


class Tracker:
    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[Detection], frame: int, now: float):
        events = []
        visible = []
        # Greedily match nearest pairs. Each detection and track can be used once.
        pairs = sorted(
            (dist(track.detection.center, detection.center), track.id, index)
            for track in self.tracks.values()
            for index, detection in enumerate(detections)
            if track.detection.label == detection.label
        )
        matched = set()
        used = set()
        for distance, track_id, index in pairs:
            if distance > MAX_STEP:
                break
            if track_id in matched or index in used:
                continue
            track = self.tracks[track_id]
            detection = detections[index]
            kind = track.observe(detection, frame, now)
            if kind:
                events.append(Event(kind, track.id, detection.label, now, detection.center))
            visible.append(track)
            matched.add(track_id)
            used.add(index)

        for track_id, track in list(self.tracks.items()):
            if track_id in matched:
                continue
            if not track.confirmed or now - track.last_seen >= LOST_AFTER:
                del self.tracks[track_id]
                if track.confirmed:
                    last = track.detection
                    events.append(Event("DISAPPEARED", track_id, last.label, now, last.center))

        for index, detection in enumerate(detections):
            if index not in used:
                center = detection.center
                self.tracks[self.next_id] = Track(
                    self.next_id, detection, frame, now, center, now, center
                )
                self.next_id += 1

        return visible, events
