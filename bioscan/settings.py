"""Loads the settings file (bioscan.toml).

The file is looked for in this order: the path given with --config, the
BIOSCAN_CONFIG environment variable, /etc/bioscan/bioscan.toml, then
bioscan.toml in the project folder. Anything missing uses the default.

A mistake in the file never stops the scanner from starting: a bad value is
replaced by its default and a warning is shown on the display, because a Pi
with no keyboard that refuses to boot is worse than one running on defaults.
"""

import logging
import os
import pathlib
from dataclasses import dataclass, field

try:
    import tomllib
except ImportError:            # Python < 3.11
    import tomli as tomllib

from . import config

log = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEARCH_PATHS = [pathlib.Path("/etc/bioscan/bioscan.toml"), ROOT / "bioscan.toml"]


@dataclass
class Settings:
    camera_index: object = config.CAMERA_INDEX      # int, or a device path like /dev/v4l/by-id/...
    frame_width: int = config.FRAME_WIDTH
    frame_height: int = config.FRAME_HEIGHT

    model_path: str = "models"          # a folder (searched for .tflite files) or one file
    spirulina_path: str = ""            # optional: name the two single-species models exactly
    chlorella_path: str = ""
    cross_model_iou: float = 0.5        # two models claiming one cell above this overlap: keep the surer one
    use_stub: bool = False
    conf_threshold: float = config.CONF_THRESHOLD

    threshold_percent: float = config.ALERT_THRESHOLD * 100
    cooldown_minutes: float = config.ALERT_COOLDOWN_S / 60
    sample_name: str = config.SAMPLE_NAME

    email_enabled: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: list = field(default_factory=list)
    dry_run: bool = False

    interval_minutes: float = 5.0
    settle_seconds: float = config.SETTLE_S
    grid_pitch_steps: int = config.GRID_PITCH_STEPS

    stage_enabled: bool = True
    serial_port: str = "auto"

    data_dir: str = "data"
    retry_seconds: float = 5.0
    min_free_disk_mb: float = 500
    log_max_mb: float = 5
    log_backups: int = 5
    keep_result_months: int = 24

    display_host: str = config.DISPLAY_HOST
    display_port: int = config.DISPLAY_PORT

    source: str = "defaults"        # which file the settings came from
    warnings: list = field(default_factory=list)

    @property
    def threshold(self):
        return self.threshold_percent / 100

    @property
    def interval_seconds(self):
        return self.interval_minutes * 60

    def path(self, value):
        """Resolve a relative path against the project folder, so it doesn't depend on the working directory."""
        p = pathlib.Path(value)
        return str(p if p.is_absolute() else ROOT / p)

    @property
    def data_path(self):
        return self.path(self.data_dir)


def _positive(v):
    return v > 0


def _non_negative(v):
    return v >= 0


def _percent(v):
    return 0 < v < 100


def _port(v):
    return 0 < v < 65536


def _camera(v):
    return (isinstance(v, int) and v >= 0) or (isinstance(v, str) and v.strip() != "")


def _email_list(v):
    return all(isinstance(a, str) and "@" in a for a in v)


NUMBER = (int, float)

# section -> key -> (Settings field, accepted types, extra check or None)
SCHEMA = {
    "camera": {
        "index": ("camera_index", (int, str), _camera),
        "width": ("frame_width", int, _positive),
        "height": ("frame_height", int, _positive),
    },
    "model": {
        "path": ("model_path", str, None),
        "spirulina_path": ("spirulina_path", str, None),
        "chlorella_path": ("chlorella_path", str, None),
        "cross_model_iou": ("cross_model_iou", NUMBER, lambda v: 0 < v <= 1),
        "use_stub": ("use_stub", bool, None),
        "confidence": ("conf_threshold", NUMBER, lambda v: 0 < v < 1),
    },
    "alerts": {
        "threshold_percent": ("threshold_percent", NUMBER, _percent),
        "cooldown_minutes": ("cooldown_minutes", NUMBER, _non_negative),
        "sample_name": ("sample_name", str, None),
        "dry_run": ("dry_run", bool, None),
    },
    "email": {
        "enabled": ("email_enabled", bool, None),
        "smtp_host": ("smtp_host", str, None),
        "smtp_port": ("smtp_port", int, _port),
        "username": ("smtp_user", str, None),
        "password": ("smtp_password", str, None),
        "from": ("email_from", str, None),
        "to": ("email_to", list, _email_list),
    },
    "scan": {
        "interval_minutes": ("interval_minutes", NUMBER, _non_negative),
        "settle_seconds": ("settle_seconds", NUMBER, _non_negative),
        "grid_pitch_steps": ("grid_pitch_steps", int, _positive),
    },
    "stage": {
        "enabled": ("stage_enabled", bool, None),
        "serial_port": ("serial_port", str, None),
    },
    "system": {
        "data_dir": ("data_dir", str, None),
        "retry_seconds": ("retry_seconds", NUMBER, _positive),
        "min_free_disk_mb": ("min_free_disk_mb", NUMBER, _non_negative),
        "log_max_mb": ("log_max_mb", NUMBER, _positive),
        "log_backups": ("log_backups", int, _positive),
        "keep_result_months": ("keep_result_months", int, _positive),
    },
    "display": {
        "host": ("display_host", str, None),
        "port": ("display_port", int, _port),
    },
}

# Email settings can also come from the environment, which wins over the file.
ENV_OVERRIDES = {
    config.SMTP_HOST_ENV: ("smtp_host", str),
    config.SMTP_PORT_ENV: ("smtp_port", int),
    config.SMTP_USER_ENV: ("smtp_user", str),
    config.SMTP_PASSWORD_ENV: ("smtp_password", str),
    config.EMAIL_FROM_ENV: ("email_from", str),
    config.EMAIL_TO_ENV: ("email_to", list),
}


def find_config(explicit=None, env=os.environ):
    if explicit:
        return pathlib.Path(explicit)
    if env.get("BIOSCAN_CONFIG"):
        return pathlib.Path(env["BIOSCAN_CONFIG"])
    for candidate in SEARCH_PATHS:
        if candidate.exists():
            return candidate
    return None


def _type_ok(value, types):
    # TOML booleans are Python bools, which also count as ints; don't let them through as numbers.
    if isinstance(value, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
        return False
    return isinstance(value, types)


def apply_values(settings, data):
    for section, values in data.items():
        if section not in SCHEMA:
            settings.warnings.append(f"Unknown section [{section}] ignored")
            continue
        if not isinstance(values, dict):
            settings.warnings.append(f"[{section}] should be a section, not a single value")
            continue
        for key, value in values.items():
            if key not in SCHEMA[section]:
                settings.warnings.append(f"Unknown setting {section}.{key} ignored")
                continue
            name, types, check = SCHEMA[section][key]
            if not _type_ok(value, types) or (check is not None and not check(value)):
                settings.warnings.append(
                    f"{section}.{key} = {value!r} isn't valid; using the default {getattr(settings, name)!r}")
                continue
            setattr(settings, name, float(value) if types is NUMBER else value)


def apply_env(settings, env):
    for var, (name, kind) in ENV_OVERRIDES.items():
        raw = env.get(var, "").strip()
        if not raw:
            continue
        if kind is int:
            try:
                settings.smtp_port = int(raw)
            except ValueError:
                settings.warnings.append(f"{var}={raw!r} isn't a number; ignored")
        elif kind is list:
            settings.email_to = [a.strip() for a in raw.split(",") if a.strip()]
        else:
            setattr(settings, name, raw)


def load_settings(explicit=None, env=os.environ):
    settings = Settings()
    path = find_config(explicit, env)
    if path is None:
        settings.warnings.append("No settings file found; using defaults")
    else:
        try:
            with open(path, "rb") as fh:
                data = tomllib.load(fh)
        except FileNotFoundError:
            settings.warnings.append(f"Settings file {path} not found; using defaults")
        except (OSError, tomllib.TOMLDecodeError) as exc:
            settings.warnings.append(f"Couldn't read {path} ({exc}); using defaults")
        else:
            settings.source = str(path)
            apply_values(settings, data)
    apply_env(settings, env)
    for warning in settings.warnings:
        log.warning("Settings: %s", warning)
    return settings
