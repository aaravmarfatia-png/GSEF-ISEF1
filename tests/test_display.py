"""Local display routes and CLI wiring."""

import pytest

from bioscan import __main__ as cli
from bioscan.display import create_app, mjpeg_stream
from bioscan.state import SharedState


def test_stats_and_page():
    state = SharedState(model_mode="stub")
    state.update(status="okay", live_ratio=0.01)
    client = create_app(state).test_client()
    data = client.get("/stats").get_json()
    assert data["status"] == "okay" and data["model_mode"] == "stub"
    page = client.get("/")
    assert page.status_code == 200 and b"/video_feed" in page.data


def test_mjpeg_stream_yields_frames():
    state = SharedState()
    state.set_jpeg(b"\xff\xd8abc")
    chunks = list(mjpeg_stream(state, fps=1000, max_frames=2))
    assert len(chunks) == 2 and b"\xff\xd8abc" in chunks[0]


def test_state_rejects_unknown_fields():
    with pytest.raises(KeyError):
        SharedState().update(not_a_field=1)


def test_cli_camera_index_flag():
    args = cli.build_parser().parse_args(["--camera-index", "2", "--stub", "--no-stage"])
    assert args.camera_index == 2 and args.stub and args.no_stage


def test_cli_missing_model_is_reported_not_fatal(tmp_path):
    # Running unattended, a missing model must not stop the program: the
    # start-up check reports it and the service keeps retrying.
    from bioscan.service import Service
    from bioscan.settings import Settings
    from fakes import FakeVideoCapture
    from bioscan.camera import WebcamSource

    args = cli.build_parser().parse_args(["--model", str(tmp_path / "nope.tflite"), "--no-stage"])
    settings = cli.apply_overrides(Settings(data_dir=str(tmp_path)), args)
    service = Service(settings, start_display=False,
                      camera_opener=lambda: WebcamSource(0, capture_factory=FakeVideoCapture).open())
    checks = {c["name"]: c for c in service.self_check()}
    assert not checks["Model"]["ok"] and "nope.tflite" in checks["Model"]["detail"]
    assert "nope.tflite" in service.state.snapshot()["problems"]["model"]


def test_confirm_home_button_route():
    pressed = []
    client = create_app(SharedState(), on_confirm_home=lambda: pressed.append(1)).test_client()
    assert client.post("/stage/confirm-home").get_json() == {"ok": True}
    assert pressed == [1]
    assert create_app(SharedState()).test_client().post("/stage/confirm-home").status_code == 404
