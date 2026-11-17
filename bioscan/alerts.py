"""Email alerts when contamination reaches the threshold.

The on-screen alert works offline. Email needs a network connection at the
time; if it fails or isn't configured, that is logged and recorded but the
scanner keeps running.
"""

import logging
import os
import smtplib
import ssl
import time
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Optional

from . import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmailSettings:
    host: str
    port: int
    user: str
    password: str
    sender: str
    recipients: tuple

    @classmethod
    def from_env(cls, env=os.environ):
        """Read settings from the environment; None if host or recipients are missing."""
        host = env.get(config.SMTP_HOST_ENV, "").strip()
        recipients = tuple(a.strip() for a in env.get(config.EMAIL_TO_ENV, "").split(",") if a.strip())
        if not host or not recipients:
            return None
        user = env.get(config.SMTP_USER_ENV, "").strip()
        return cls(
            host=host,
            port=int(env.get(config.SMTP_PORT_ENV, "587") or 587),
            user=user,
            password=env.get(config.SMTP_PASSWORD_ENV, ""),
            sender=env.get(config.EMAIL_FROM_ENV, "").strip() or user,
            recipients=recipients,
        )


class EmailNotifier:
    def __init__(self, settings, smtp_factory=smtplib.SMTP, smtp_ssl_factory=smtplib.SMTP_SSL):
        self.settings = settings
        self._smtp = smtp_factory
        self._smtp_ssl = smtp_ssl_factory

    def send(self, subject, body, attachment_jpeg=None):
        """Send one email and return whether it went through."""
        s = self.settings
        if s is None:
            log.warning("Email isn't set up (%s, %s), so the alert is only on screen",
                        config.SMTP_HOST_ENV, config.EMAIL_TO_ENV)
            return False

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = s.sender
        msg["To"] = ", ".join(s.recipients)
        msg.set_content(body)
        if attachment_jpeg:
            msg.add_attachment(attachment_jpeg, maintype="image", subtype="jpeg", filename="field.jpg")

        # Port 465 uses TLS from the start; anything else upgrades with STARTTLS.
        try:
            context = ssl.create_default_context()
            if s.port == 465:
                server = self._smtp_ssl(s.host, s.port, timeout=config.SMTP_TIMEOUT_S, context=context)
            else:
                server = self._smtp(s.host, s.port, timeout=config.SMTP_TIMEOUT_S)
            with server:
                if s.port != 465:
                    server.starttls(context=context)
                if s.user:
                    server.login(s.user, s.password)
                server.send_message(msg)
        except (OSError, smtplib.SMTPException) as exc:
            log.error("Couldn't send the alert email: %s", exc)
            return False
        log.info("Sent alert email to %s", ", ".join(s.recipients))
        return True


class DryRunNotifier:
    """Writes alerts to a log file instead of emailing them, for practice runs."""

    def __init__(self, log_path=os.path.join(config.RESULTS_DIR, "dry_run_alerts.log")):
        self.log_path = log_path
        self.sent = []

    def send(self, subject, body, attachment_jpeg=None):
        self.sent.append(subject)
        log.info("Dry run, not emailing: %s", subject)
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\nSubject: {subject}\n{body}\n")
        # Nothing was emailed, so the scan log should say so.
        return False


@dataclass
class AlertRecord:
    pass_number: int
    ratio: float
    target: int
    contaminant: int
    consensus_time: float   # when the pass result became final
    alert_time: float       # when the alert was generated, after the send attempt
    emailed: bool

    @property
    def latency_s(self):
        return self.alert_time - self.consensus_time


@dataclass
class AlertManager:
    """Alerts when a finished pass is at or above the threshold, at most once per cooldown."""

    notifier: object
    threshold: float = config.ALERT_THRESHOLD
    cooldown_s: float = config.ALERT_COOLDOWN_S
    sample_name: str = config.SAMPLE_NAME
    clock: object = time.time
    last_alert: Optional[AlertRecord] = field(default=None, init=False)

    def evaluate(self, pass_number, target, contaminant, ratio, consensus_time, frame_jpeg=None):
        if target + contaminant == 0 or ratio < self.threshold:
            return None
        if self.last_alert and consensus_time - self.last_alert.consensus_time < self.cooldown_s:
            log.info("Contamination is %.2f%%, but an alert was sent recently", ratio * 100)
            return None

        subject = (f"[BioScan] {self.sample_name}: contamination {ratio * 100:.2f}% "
                   f"(limit {self.threshold * 100:.0f}%)")
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(consensus_time))
        body = (
            f"Sample: {self.sample_name}\n"
            f"Scan pass: {pass_number}\n"
            f"Arthrospira platensis: {target}\n"
            f"Chlorella vulgaris: {contaminant}\n"
            f"Contamination: {ratio * 100:.2f}%\n"
            f"Alert limit: {self.threshold * 100:.2f}%\n"
            f"Time: {when}\n"
        )
        emailed = self.notifier.send(subject, body, frame_jpeg)
        self.last_alert = AlertRecord(pass_number, ratio, target, contaminant,
                                      consensus_time, self.clock(), emailed)
        return self.last_alert
