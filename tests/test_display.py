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


def test_cli_missing_model_exits_cleanly(tmp_path):
    assert cli.main(["--model", str(tmp_path / "nope.tflite"), "--no-stage"]) == 2
