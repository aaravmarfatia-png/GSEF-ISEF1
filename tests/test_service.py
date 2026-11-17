"""The unattended service: self-check, logging, results files, restarts and shutdown."""

import glob
import logging
import os
import threading

from bioscan import service as svc
from bioscan.camera import CameraError, WebcamSource
from bioscan.service import Service
from bioscan.settings import Settings
from fakes import FakeVideoCapture


def settings(tmp_path, **kw):
    base = dict(data_dir=str(tmp_path / "data"), use_stub=True, settle_seconds=0, retry_seconds=0.01,
                interval_minutes=0, dry_run=True)
    base.update(kw)
    return Settings(**base)


def camera(fail_first=0):
    calls = []

    def opener():
        calls.append(1)
        if len(calls) <= fail_first:
            raise CameraError("no webcam at index 0")
        return WebcamSource(0, capture_factory=FakeVideoCapture, warmup_frames=0).open()

    return opener


def make_service(tmp_path, fail_camera=0, **kw):
    return Service(settings(tmp_path, **kw), simulate_stage=True, start_display=False,
                   camera_opener=camera(fail_camera))


def test_runs_passes_then_shuts_down_safely(tmp_path):
    service = make_service(tmp_path, fail_camera=2)     # self-check and first open fail, then it appears
    assert service.run(passes=2) == 0
    fw = service._sim_serial.fw
    assert service.passes_done == 2
    assert (fw.x_pos, fw.y_pos) == (0, 0)                # stage back at the start
    assert all(p.value() == 0 for p in fw.x_pins + fw.y_pins)   # coils off
    assert service._sim_serial.sent[-1] == "RELEASE"
    snap = service.state.snapshot()
    assert snap["activity"] == "stopping" and snap["problems"] == {}
    checks = {c["name"]: c for c in snap["checks"]}
    assert not checks["Webcam"]["ok"] and checks["Pico"]["ok"] and checks["Model"]["ok"]
    results = glob.glob(os.path.join(service.results_dir, "scan_log_*.csv"))
    assert len(results) == 1 and len(open(results[0]).read().splitlines()) == 3


def test_stop_during_a_pass_still_returns_home(tmp_path):
    service = make_service(tmp_path, interval_minutes=10)
    thread = threading.Thread(target=service.run)
    thread.start()
    for _ in range(500):
        if service.state.snapshot()["stop_index"] >= 3:
            break
        threading.Event().wait(0.01)
    service.stop()
    thread.join(timeout=30)
    fw = service._sim_serial.fw
    assert not thread.is_alive()
    assert (fw.x_pos, fw.y_pos) == (0, 0)
    assert all(p.value() == 0 for p in fw.x_pins + fw.y_pins)


def test_critical_result_is_shown_again_after_a_restart(tmp_path):
    first = make_service(tmp_path)
    first.state.update(status="critical", last_pass={"pass": 4, "ratio": 0.03, "target": 97, "contaminant": 3},
                       last_alert={"text": "3.00% (email not sent)", "emailed": False})
    first._save_last_result()
    second = make_service(tmp_path)
    second._restore_last_result()
    assert second.state.snapshot()["status"] == "critical"


def test_power_loss_mid_move_pauses_until_someone_confirms(tmp_path):
    service = make_service(tmp_path)
    assert service.ensure_stage()
    service.positions.save("old-boot", 400, 0, moving=True)
    service._drop_stage(Exception("simulated power cut"))
    service._sim_serial = type(service._sim_serial)()       # the Pico restarted
    assert not service.ensure_stage()
    snap = service.state.snapshot()
    assert snap["stage_uncertain"] and "Slide is at start" in snap["problems"]["stage"]
    assert service._sim_serial.fw.steps_taken == 0          # nothing moved while uncertain
    service.confirm_home()
    service._handle_confirm_home()
    assert service.ensure_stage() and not service.state.snapshot()["stage_uncertain"]


def test_low_disk_space_is_shown(tmp_path):
    service = Service(settings(tmp_path, min_free_disk_mb=500), start_display=False,
                      camera_opener=camera(), disk_free=lambda path: 120.0)
    service.housekeeping()
    assert "120 MB free" in service.state.snapshot()["problems"]["disk"]


def test_logs_rotate_and_stay_bounded(tmp_path):
    s = settings(tmp_path, log_max_mb=0.001, log_backups=2)     # ~1 KB per file
    path = svc.setup_logging(s)
    log = logging.getLogger("bioscan.test")
    try:
        for n in range(200):
            log.info("line %d %s", n, "x" * 40)
        files = sorted(os.listdir(os.path.dirname(path)))
        assert files == ["bioscan.log", "bioscan.log.1", "bioscan.log.2"]
        assert all(os.path.getsize(os.path.join(os.path.dirname(path), f)) < 2048 for f in files)
        assert logging.getLogger("werkzeug").level == logging.WARNING
    finally:
        for h in [h for h in logging.getLogger().handlers if getattr(h, "_bioscan", False)]:
            logging.getLogger().removeHandler(h)
            h.close()


def test_old_monthly_results_are_pruned(tmp_path):
    for month in ("2025-01", "2025-02", "2025-03", "2025-04"):
        (tmp_path / f"scan_log_{month}.csv").write_text("x")
    removed = svc.prune_results(str(tmp_path), keep_months=2)
    assert [os.path.basename(p) for p in removed] == ["scan_log_2025-01.csv", "scan_log_2025-02.csv"]
    assert sorted(os.listdir(tmp_path)) == ["scan_log_2025-03.csv", "scan_log_2025-04.csv"]
