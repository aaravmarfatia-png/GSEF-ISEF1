"""Email alerts when contamination reaches the threshold.

The on-screen alert works offline. Email needs a network connection at the
time; if it fails or isn't configured, that is logged and recorded but the
scanner keeps running.
"""

import json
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

    @classmethod
    def from_settings(cls, s):
        """Build from the settings file; None if email is turned off or not filled in."""
        if not s.email_enabled or not s.smtp_host.strip() or not s.email_to:
            return None
        return cls(host=s.smtp_host.strip(), port=s.smtp_port, user=s.smtp_user.strip(),
                   password=s.smtp_password, sender=s.email_from.strip() or s.smtp_user.strip(),
                   recipients=tuple(s.email_to))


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


class AlertQueue:
    """Alert emails that couldn't be sent yet, saved on the SD card.

    The queue survives restarts and power cuts. It is capped at `max_items`;
    if it ever fills up, the oldest alert is dropped (and logged) first.
    """

    def __init__(self, path, max_items=200):
        self.path = path
        self.max_items = max_items
        self.items = self._load()

    def _load(self):
        try:
            with open(self.path) as fh:
                items = json.load(fh)
            if not isinstance(items, list):
                raise ValueError("not a list")
            return [i for i in items if isinstance(i, dict) and "subject" in i and "body" in i]
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            # Keep the damaged file for a person to look at, and start a fresh queue.
            log.error("Alert queue %s is unreadable (%s); starting an empty queue", self.path, exc)
            try:
                os.replace(self.path, self.path + ".damaged")
            except OSError:
                pass
            return []

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.items, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def __len__(self):
        return len(self.items)

    def add(self, subject, body, created=None):
        self.items.append({"subject": subject, "body": body, "created": created or time.time()})
        while len(self.items) > self.max_items:
            dropped = self.items.pop(0)
            log.error("Alert queue is full; dropped the oldest alert: %s", dropped["subject"])
        self._save()
        log.warning("Alert email queued; %d waiting to send", len(self.items))

    def flush(self, notifier):
        """Try to send queued alerts, oldest first. Stops at the first failure. Returns how many were sent."""
        sent = 0
        while self.items:
            item = self.items[0]
            queued_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(item["created"]))
            body = item["body"] + f"\n(This alert was raised at {queued_at} and sent late because email wasn't reachable.)\n"
            if not notifier.send(item["subject"], body):
                break
            self.items.pop(0)
            self._save()
            sent += 1
        if sent:
            log.info("Sent %d queued alert email(s); %d still waiting", sent, len(self.items))
        return sent


class QueueingNotifier:
    """Sends by email, and queues the alert for later if sending fails."""

    def __init__(self, email, queue):
        self.email = email
        self.queue = queue

    @property
    def configured(self):
        return self.email.settings is not None

    def send(self, subject, body, attachment_jpeg=None):
        if not self.configured:
            # Retrying would never succeed; the alert is still on screen and in the scan log.
            self.email.send(subject, body)
            return False
        # Send in order: if older alerts are still waiting, this one waits behind them.
        if len(self.queue) == 0 and self.email.send(subject, body, attachment_jpeg):
            return True
        self.queue.add(subject, body)
        return False

    def retry(self):
        if self.configured and len(self.queue):
            return self.queue.flush(self.email)
        return 0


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
