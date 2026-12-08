import pytest

from eye_tracker.features import empty_features
from eye_tracker.session import SessionStore


def test_create_store_and_reload(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create({"participant": "P 01/../x"})
    assert "/" not in session.id and ".." not in session.id
    session.add_frame(0, 1000.5, "calibration", b"\xff\xd8jpeg")
    session.add_frame(1, 1066.0, "live", None)  # live frame whose image is not kept
    with pytest.raises(KeyError):
        session.add_frame(0, 1.0, "live", b"x")
    with pytest.raises(ValueError):
        session.add_frame(2, 1.0, "nonsense", b"x")
    assert [r["frame_idx"] for r in session.pending_frames()] == ["0"]

    row = empty_features()
    row.update(face_found=1.0, gaze_yaw=3.25)
    session.add_features(0, 1000.5, row)
    session.add_features(0, 1000.5, row)  # second write of the same frame is ignored
    assert session.pending_frames() == []
    session.add_events([{"type": "marker", "t_ms": 5.0}])
    with pytest.raises(ValueError):
        session.add_events([{"no_type": 1}])

    reopened = SessionStore(tmp_path).get(session.id)
    features = reopened.read_features()
    assert len(features) == 1 and features[0]["gaze_yaw"] == 3.25 and features[0]["t_ms"] == 1000.5
    assert features[0]["head_yaw"] != features[0]["head_yaw"]  # NaN survives the round trip
    assert reopened.read_events() == [{"type": "marker", "t_ms": 5.0}]
    assert reopened.pending_frames() == []


@pytest.mark.parametrize("bad", ["", "..", "../etc", "20260101-000000_a_zzzz", "x/20260101-000000_a_0000"])
def test_bad_session_ids_rejected(tmp_path, bad):
    with pytest.raises(KeyError):
        SessionStore(tmp_path).get(bad)
