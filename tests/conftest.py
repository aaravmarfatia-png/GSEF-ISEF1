import sys
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fakes import FakeSMTP, FakeVideoCapture  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_fakes():
    FakeVideoCapture.instances.clear()
    FakeSMTP.sessions.clear()
    FakeSMTP.fail_with = None
    yield
