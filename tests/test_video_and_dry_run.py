"""Video file in place of the webcam, dry-run alerts, and the new CLI flags."""

import pytest

from bioscan import __main__ as cli
from bioscan.alerts import AlertManager, DryRunNotifier
from bioscan.camera import CameraError, VideoFileSource
from bioscan.simulate import make_sample_video


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    make_sample_video(path, seconds=1, fps=10, size=(160, 120))
    return path


def test_video_source_reads_and_loops(video):
    with VideoFileSource(video, realtime=False) as src:
        assert src.fps == pytest.approx(10)
        frames = [src.read() for _ in range(25)]     # 10 frames in the file, so it loops
    assert frames[0].shape == (120, 160, 3)


def test_video_source_stops_at_end_without_loop(video):
    with VideoFileSource(video, loop=False, realtime=False) as src:
        for _ in range(10):
            src.read()
        with pytest.raises(CameraError, match="no more frames"):
            src.read()


def test_video_source_paces_to_file_frame_rate(video):
    now = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    with VideoFileSource(video, clock=lambda: now[0], sleep=sleep) as src:
        for _ in range(3):
            src.read()
    assert sleeps == pytest.approx([0.1, 0.1, 0.1])


def test_missing_video_raises(tmp_path):
    with pytest.raises(CameraError, match="Couldn't open video"):
        VideoFileSource(tmp_path / "nope.mp4").open()


def test_dry_run_logs_instead_of_emailing(tmp_path):
    log_path = tmp_path / "dry.log"
    notifier = DryRunNotifier(log_path=str(log_path))
    record = AlertManager(notifier).evaluate(1, 49, 1, 0.02, consensus_time=0.0)
    assert record is not None and record.emailed is False
    assert "contamination 2.00%" in log_path.read_text()
    assert len(notifier.sent) == 1


def test_cli_practice_flags():
    args = cli.build_parser().parse_args(["--video", "a.mp4", "--dry-run", "--simulate-stage", "--stub"])
    assert args.video == "a.mp4" and args.dry_run and args.simulate_stage
