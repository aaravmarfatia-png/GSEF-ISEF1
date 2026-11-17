"""Alerts are never lost: unsent emails are queued on disk and retried."""

import json

from bioscan.alerts import AlertManager, AlertQueue, EmailNotifier, EmailSettings, QueueingNotifier
from bioscan.detector import Detection
from bioscan.scanner import Scanner
from bioscan.state import SharedState
from fakes import FakeSMTP, ScriptedDetector, StaticFrames

SETTINGS = EmailSettings(host="smtp.example.com", port=587, user="pi@example.com", password="pw",
                         sender="pi@example.com", recipients=("a@example.com",))


class SwitchableEmail:
    """An email sender whose network can be switched off and on."""

    def __init__(self, online=False):
        self.online = online
        self.settings = SETTINGS
        self.sent = []

    def send(self, subject, body, attachment_jpeg=None):
        if self.online:
            self.sent.append((subject, body))
        return self.online


def test_failed_send_is_queued_and_survives_a_restart(tmp_path):
    path = str(tmp_path / "outbox.json")
    notifier = QueueingNotifier(SwitchableEmail(online=False), AlertQueue(path))
    assert notifier.send("alert 1", "body") is False
    assert len(notifier.queue) == 1
    assert len(AlertQueue(path)) == 1                         # read back as after a reboot
    assert json.load(open(path))[0]["subject"] == "alert 1"


def test_retry_sends_oldest_first_and_empties_the_queue(tmp_path):
    email = SwitchableEmail(online=False)
    notifier = QueueingNotifier(email, AlertQueue(str(tmp_path / "outbox.json")))
    notifier.send("first", "b1")
    notifier.send("second", "b2")
    assert notifier.retry() == 0 and len(notifier.queue) == 2   # still offline
    email.online = True
    assert notifier.retry() == 2
    assert [s for s, _ in email.sent] == ["first", "second"]
    assert "sent late" in email.sent[0][1]
    assert len(AlertQueue(str(tmp_path / "outbox.json"))) == 0


def test_new_alert_waits_behind_queued_ones(tmp_path):
    email = SwitchableEmail(online=False)
    notifier = QueueingNotifier(email, AlertQueue(str(tmp_path / "outbox.json")))
    notifier.send("old", "b")
    email.online = True
    assert notifier.send("new", "b") is False                # queued so the order is kept
    notifier.retry()
    assert [s for s, _ in email.sent] == ["old", "new"]


def test_retry_stops_at_first_failure(tmp_path):
    class FailsSecond(SwitchableEmail):
        def send(self, subject, body, attachment_jpeg=None):
            ok = len(self.sent) == 0
            if ok:
                self.sent.append((subject, body))
            return ok

    queue = AlertQueue(str(tmp_path / "outbox.json"))
    for n in range(3):
        queue.add(f"a{n}", "b")
    assert queue.flush(FailsSecond()) == 1
    assert [i["subject"] for i in queue.items] == ["a1", "a2"]


def test_queue_is_capped_and_drops_oldest(tmp_path):
    queue = AlertQueue(str(tmp_path / "outbox.json"), max_items=3)
    for n in range(5):
        queue.add(f"a{n}", "b")
    assert [i["subject"] for i in queue.items] == ["a2", "a3", "a4"]


def test_damaged_queue_file_is_set_aside(tmp_path):
    path = tmp_path / "outbox.json"
    path.write_text("{not json")
    queue = AlertQueue(str(path))
    assert len(queue) == 0
    assert (tmp_path / "outbox.json.damaged").exists()
    queue.add("after", "b")
    assert len(AlertQueue(str(path))) == 1


def test_unconfigured_email_is_not_queued(tmp_path):
    notifier = QueueingNotifier(EmailNotifier(None), AlertQueue(str(tmp_path / "outbox.json")))
    assert notifier.send("s", "b") is False
    assert len(notifier.queue) == 0 and notifier.retry() == 0


def test_real_smtp_failure_goes_to_the_queue(tmp_path):
    FakeSMTP.fail_with = OSError("Network is unreachable")
    notifier = QueueingNotifier(EmailNotifier(SETTINGS, smtp_factory=FakeSMTP),
                                AlertQueue(str(tmp_path / "outbox.json")))
    assert notifier.send("s", "b") is False and len(notifier.queue) == 1
    FakeSMTP.fail_with = None
    assert notifier.retry() == 1 and len(FakeSMTP.sessions) == 1


def test_display_shows_critical_while_the_email_is_queued(tmp_path):
    t = Detection(0, 0, 5, 5, 0, 0.9)
    c = Detection(0, 0, 5, 5, 1, 0.9)
    state = SharedState()
    notifier = QueueingNotifier(SwitchableEmail(online=False), AlertQueue(str(tmp_path / "outbox.json")))
    scanner = Scanner(StaticFrames(), ScriptedDetector([[t, c]]), state, AlertManager(notifier),
                      stops=[(0, 0)] * 3, log_path=None, sleep=lambda s: None)
    result = scanner.run_pass(1)
    snap = state.snapshot()
    assert result.status == "critical" and snap["status"] == "critical"
    assert snap["last_alert"]["emailed"] is False and len(notifier.queue) == 1
