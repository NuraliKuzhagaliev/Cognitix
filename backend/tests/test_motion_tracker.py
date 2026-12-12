"""MotionTracker: follows objects that move more than their own size between samples."""

from cognitix.ml.runtime import IouTracker, MotionTracker, box_iou


def det(box: list[float], cls: str = "car") -> dict:
    return {"cls": cls, "conf": 0.9, "box": box}


def car_at(x: float, y: float = 0.5, w: float = 0.1, h: float = 0.1) -> list[float]:
    return [x, y, x + w, y + h]


def ids(tracker, boxes: list[list[float]]) -> list[str]:
    return [d["track_id"] for d in tracker.update([det(b) for b in boxes])]


def test_a_fast_car_keeps_its_id_where_the_iou_tracker_loses_it() -> None:
    # 0.07 per sample with a 0.1 box: consecutive boxes overlap by IoU 0.18 (below 0.3)
    xs = [0.05 + 0.07 * i for i in range(10)]
    assert box_iou(car_at(xs[0]), car_at(xs[1])) < 0.3
    motion, iou = MotionTracker(), IouTracker()
    got_m = {ids(motion, [car_at(x)])[0] for x in xs}
    got_i = {ids(iou, [car_at(x)])[0] for x in xs}
    assert got_m == {"t1"} and len(got_i) == 10


def test_two_cars_in_opposite_directions_keep_their_ids() -> None:
    tr = MotionTracker()
    for i in range(8):
        a, b = car_at(0.1 + 0.06 * i, 0.30), car_at(0.8 - 0.06 * i, 0.33)
        assert ids(tr, [a, b]) == ["t1", "t2"]


def test_a_lost_car_coasts_on_and_does_not_take_over_the_next_one() -> None:
    # Car t1 drives right and is lost near x=0.5; a second car arrives at that spot from the left afterwards. The IoU
    # tracker hands it t1 (stale box); the motion tracker has moved t1 on, so the newcomer gets a new id.
    tr = MotionTracker()
    for x in (0.2, 0.27, 0.34, 0.41, 0.48):
        ids(tr, [car_at(x)])
    for _ in range(2):
        tr.update([])
    newcomer = ids(tr, [car_at(0.47)])
    assert newcomer == ["t2"]
    stale = IouTracker()
    for x in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.48):
        ids(stale, [car_at(x)])
    stale.update([])
    assert ids(stale, [car_at(0.47)]) == ["t1"]


def test_a_lost_track_comes_back_on_its_predicted_path() -> None:
    tr = MotionTracker()
    for x in (0.1, 0.15, 0.2, 0.25):
        ids(tr, [car_at(x)])
    tr.update([])  # missed at 0.30
    assert ids(tr, [car_at(0.35)]) == ["t1"]


def test_a_lost_track_does_not_jump_to_a_different_object_nearby() -> None:
    tr = MotionTracker()
    for x in (0.1, 0.15, 0.2):
        ids(tr, [car_at(x)])
    tr.update([])
    # something appears beside the predicted spot (0.30) without overlapping it: not t1
    assert ids(tr, [car_at(0.30, y=0.65)]) == ["t2"]


def test_classes_sizes_and_age_are_respected() -> None:
    tr = MotionTracker(max_age=2)
    ids(tr, [car_at(0.1)])
    assert tr.update([det(car_at(0.1), "person")])[0]["track_id"] == "t2"  # another class
    assert ids(tr, [car_at(0.12, w=0.3, h=0.3)]) == ["t3"]  # three times the size: not the same car
    for _ in range(3):
        tr.update([])
    assert tr.live_ids() == set()


def test_a_parked_car_and_a_passing_one() -> None:
    tr = MotionTracker()
    parked = car_at(0.5, 0.7)
    for i in range(6):
        out = ids(tr, [parked, car_at(0.1 + 0.08 * i, 0.4)])
        assert out == ["t1", "t2"]
