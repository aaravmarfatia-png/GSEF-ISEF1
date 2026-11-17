"""Loading bioscan.toml: defaults, overrides, and mistakes that must not stop the Pi booting."""

import pathlib

import pytest

from bioscan import settings as st

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(tmp_path, text, env=None):
    path = tmp_path / "bioscan.toml"
    path.write_text(text)
    return st.load_settings(str(path), env=env or {})


def test_no_file_gives_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(st, "SEARCH_PATHS", [tmp_path / "missing.toml"])
    s = st.load_settings(env={})
    assert s.camera_index == 0 and s.threshold == pytest.approx(0.02)
    assert s.interval_seconds == 300 and s.serial_port == "auto"
    assert s.source == "defaults" and "No settings file" in s.warnings[0]


def test_shipped_file_matches_the_defaults():
    s = st.load_settings(str(ROOT / "bioscan.toml"), env={})
    assert s.warnings == []
    defaults = st.Settings()
    for name in st.Settings.__dataclass_fields__:
        if name not in ("source", "warnings"):
            assert getattr(s, name) == getattr(defaults, name), name


def test_values_are_read(tmp_path):
    s = load(tmp_path, """
[camera]
index = "/dev/v4l/by-id/usb-cam-video-index0"
[alerts]
threshold_percent = 3.5
[email]
smtp_host = "smtp.example.com"
to = ["a@example.com", "b@example.com"]
[scan]
interval_minutes = 10
""")
    assert s.warnings == []
    assert s.camera_index == "/dev/v4l/by-id/usb-cam-video-index0"
    assert s.threshold == pytest.approx(0.035)
    assert s.email_to == ["a@example.com", "b@example.com"]
    assert s.interval_seconds == 600


@pytest.mark.parametrize("text,field,default", [
    ("[alerts]\nthreshold_percent = 0", "threshold_percent", 2.0),
    ("[alerts]\nthreshold_percent = \"2\"", "threshold_percent", 2.0),
    ("[camera]\nindex = -1", "camera_index", 0),
    ("[camera]\nindex = true", "camera_index", 0),
    ("[email]\nto = \"not-a-list@example.com\"", "email_to", []),
    ("[email]\nto = [\"no-at-sign\"]", "email_to", []),
    ("[display]\nport = 70000", "display_port", 5050),
    ("[system]\nretry_seconds = 0", "retry_seconds", 5.0),
])
def test_bad_value_falls_back_to_default_with_warning(tmp_path, text, field, default):
    s = load(tmp_path, text)
    assert getattr(s, field) == default
    assert len(s.warnings) == 1 and "isn't valid" in s.warnings[0]


def test_unknown_keys_are_warned_about(tmp_path):
    s = load(tmp_path, "[alerts]\nthreshhold_percent = 5\n[extras]\nx = 1\n")
    assert s.threshold_percent == 2.0
    assert any("alerts.threshhold_percent" in w for w in s.warnings)
    assert any("[extras]" in w for w in s.warnings)


def test_broken_file_still_starts_on_defaults(tmp_path):
    s = load(tmp_path, "[alerts\nthreshold_percent = ")
    assert s.threshold_percent == 2.0 and s.source == "defaults"
    assert "Couldn't read" in s.warnings[0]


def test_environment_overrides_email(tmp_path):
    s = load(tmp_path, "[email]\npassword = \"from-file\"\n",
             env={"BIOSCAN_SMTP_PASSWORD": "from-env", "BIOSCAN_EMAIL_TO": "x@example.com, y@example.com",
                  "BIOSCAN_SMTP_PORT": "465"})
    assert s.smtp_password == "from-env"
    assert s.email_to == ["x@example.com", "y@example.com"]
    assert s.smtp_port == 465


def test_search_order(tmp_path, monkeypatch):
    etc, local = tmp_path / "etc.toml", tmp_path / "local.toml"
    etc.write_text("[alerts]\nsample_name = \"etc\"\n")
    local.write_text("[alerts]\nsample_name = \"local\"\n")
    monkeypatch.setattr(st, "SEARCH_PATHS", [etc, local])
    assert st.load_settings(env={}).sample_name == "etc"
    etc.unlink()
    assert st.load_settings(env={}).sample_name == "local"
    other = tmp_path / "other.toml"
    other.write_text("[alerts]\nsample_name = \"env\"\n")
    assert st.load_settings(env={"BIOSCAN_CONFIG": str(other)}).sample_name == "env"


def test_relative_paths_are_inside_the_project():
    s = st.Settings()
    assert s.path("models/model.tflite") == str(ROOT / "models" / "model.tflite")
    assert s.path("/abs/data") == "/abs/data"
