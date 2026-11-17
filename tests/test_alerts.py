"""Email alerting at the 2 % limit (SMTP mocked)."""

import smtplib

import pytest

from bioscan.alerts import AlertManager, EmailNotifier, EmailSettings
from fakes import FakeSMTP

ENV = {
    "BIOSCAN_SMTP_HOST": "smtp.example.com",
    "BIOSCAN_SMTP_PORT": "587",
    "BIOSCAN_SMTP_USER": "scanner@example.com",
    "BIOSCAN_SMTP_PASSWORD": "app-password",
    "BIOSCAN_EMAIL_TO": "a@example.com, b@example.com",
}


class RecordingNotifier:
    def __init__(self, ok=True):
        self.ok = ok
        self.sent = []

    def send(self, subject, body, attachment_jpeg=None):
        self.sent.append((subject, body))
        return self.ok


def test_settings_from_env():
    s = EmailSettings.from_env(ENV)
    assert s.host == "smtp.example.com" and s.port == 587
    assert s.sender == "scanner@example.com"
    assert s.recipients == ("a@example.com", "b@example.com")


def test_settings_missing_returns_none():
    assert EmailSettings.from_env({}) is None


def test_email_sent_with_starttls_and_login():
    n = EmailNotifier(EmailSettings.from_env(ENV), smtp_factory=FakeSMTP)
    assert n.send("subj", "body", b"\xff\xd8jpeg") is True
    (session,) = FakeSMTP.sessions
    assert session.tls and session.login_args == ("scanner@example.com", "app-password")
    msg = session.messages[0]
    assert msg["Subject"] == "subj" and msg["To"] == "a@example.com, b@example.com"
    assert any(p.get_filename() == "field.jpg" for p in msg.iter_attachments())


def test_unconfigured_email_returns_false():
    assert EmailNotifier(None, smtp_factory=FakeSMTP).send("s", "b") is False
    assert FakeSMTP.sessions == []


@pytest.mark.parametrize("exc", [OSError("network unreachable"), smtplib.SMTPAuthenticationError(535, b"bad")])
def test_send_failure_does_not_raise(exc):
    FakeSMTP.fail_with = exc
    assert EmailNotifier(EmailSettings.from_env(ENV), smtp_factory=FakeSMTP).send("s", "b") is False


def test_alert_fires_exactly_at_two_percent():
    n = RecordingNotifier()
    mgr = AlertManager(n, clock=lambda: 100.5)
    assert mgr.evaluate(1, 50, 1, 1 / 51, consensus_time=100.0) is None     # 1.96 %
    rec = mgr.evaluate(2, 49, 1, 1 / 50, consensus_time=100.0)              # 2.00 %
    assert rec is not None and rec.emailed and len(n.sent) == 1
    assert rec.latency_s == pytest.approx(0.5)
    assert "2.00%" in n.sent[0][0]


def test_no_alert_for_empty_sample():
    assert AlertManager(RecordingNotifier()).evaluate(1, 0, 0, 0.0, 0.0) is None


def test_cooldown_suppresses_repeat_then_allows():
    n = RecordingNotifier()
    mgr = AlertManager(n, cooldown_s=60, clock=lambda: 0.0)
    assert mgr.evaluate(1, 90, 10, 0.1, consensus_time=0.0) is not None
    assert mgr.evaluate(2, 90, 10, 0.1, consensus_time=30.0) is None
    assert mgr.evaluate(3, 90, 10, 0.1, consensus_time=61.0) is not None
    assert len(n.sent) == 2


def test_failed_email_still_records_alert():
    rec = AlertManager(RecordingNotifier(ok=False)).evaluate(1, 90, 10, 0.1, 0.0)
    assert rec is not None and rec.emailed is False
