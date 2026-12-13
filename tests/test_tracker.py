from vision_memory.tracker import Detection, Tracker


def item(x=0.25, label="cup"):
    return Detection(label, 0.9, (x - 0.05, 0.4, x + 0.05, 0.6))


def replay(frames):
    tracker = Tracker()
    events = []
    for i, detections in enumerate(frames):
        visible, changes = tracker.update(detections, i, i / 10)
        events.extend((event.kind, event.track_id) for event in changes)
    return visible, events


def test_single_frame_false_positive():
    assert replay([[item()], [], []]) == ([], [])


def test_one_move_after_settling():
    positions = [0.2, 0.21, 0.3, 0.4, 0.5, 0.6, 0.61, 0.6, 0.61, 0.6]
    _, events = replay([[item(x)] for x in positions])
    assert events == [("APPEARED", 1), ("MOVED", 1)]


def test_brief_gap_and_jitter_do_not_create_events():
    visible, events = replay([[item()], [item()], [], [], [item(0.26)], [item()]])
    assert visible[0].id == 1
    assert events == [("APPEARED", 1)]


def test_reappearance_gets_new_id():
    _, events = replay([[item()]] * 2 + [[]] * 8 + [[item()]] * 2)
    assert events == [("APPEARED", 1), ("DISAPPEARED", 1), ("APPEARED", 2)]


def test_two_nearby_cups_with_reversed_detection_order():
    visible, events = replay([[item(0.2), item(0.32)], [item(0.31), item(0.21)]])
    assert {t.id: t.detection for t in visible} == {1: item(0.21), 2: item(0.31)}
    assert len(events) == 2


def test_different_classes_never_share_id():
    visible, _ = replay([[item()], [item()], [item(label="book")], [item(label="book")]])
    assert visible[0].id == 2


def test_distant_object_starts_another_track():
    visible, _ = replay([[item()], [item()], [item(0.9)], [item(0.9)]])
    assert visible[0].id == 2


def test_no_disappearance_at_end_of_video():
    _, events = replay([[item()]] * 15)
    assert events == [("APPEARED", 1)]
