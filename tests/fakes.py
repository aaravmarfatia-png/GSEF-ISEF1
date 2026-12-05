import numpy as np

from bioscan.simulate import SimulatedPicoSerial


def blank_frame(w=640, h=480, value=0):
    return np.full((h, w, 3), value, dtype=np.uint8)


class FakeVideoCapture:
    instances = []

    def __init__(self, index, backend=0, *, opened=True, frames=None):
        self.index = index
        self.backend = backend
        self._opened = opened
        self._frames = iter(frames) if frames is not None else None
        self.props = {}
        self.released = False
        self.reads = 0
        FakeVideoCapture.instances.append(self)

    def isOpened(self):
        return self._opened and not self.released

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        self.reads += 1
        if self._frames is None:
            return True, blank_frame(value=self.reads % 256)
        frame = next(self._frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


FirmwareSerial = SimulatedPicoSerial


class FakeInterpreter:
    def __init__(self, output, input_size=320, input_dtype=np.int8,
                 input_quant=(1 / 255, -128), output_quant=(0.0, 0), channels_first=False):
        self.output = output
        input_shape = [1, 3, input_size, input_size] if channels_first else [1, input_size, input_size, 3]
        self.input_details = [{"index": 0, "shape": np.array(input_shape),
                               "dtype": input_dtype, "quantization": input_quant}]
        self.output_details = [{"index": 1, "shape": np.array(output.shape),
                                "dtype": output.dtype.type, "quantization": output_quant}]
        self.last_input = None
        self.invocations = 0

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return self.input_details

    def get_output_details(self):
        return self.output_details

    def set_tensor(self, index, value):
        self.last_input = value

    def invoke(self):
        self.invocations += 1

    def get_tensor(self, index):
        return self.output


class FakeSMTP:
    sessions = []
    fail_with = None

    def __init__(self, host, port, timeout=0, **kw):
        if FakeSMTP.fail_with is not None:
            raise FakeSMTP.fail_with
        self.host, self.port = host, port
        self.tls = False
        self.login_args = None
        self.messages = []
        FakeSMTP.sessions.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def starttls(self, context=None):
        self.tls = True

    def login(self, user, password):
        self.login_args = (user, password)

    def send_message(self, msg):
        self.messages.append(msg)


class StaticFrames:
    def __init__(self, frame=None):
        self.frame = frame if frame is not None else blank_frame()
        self.calls = 0

    def fresh_frame(self):
        self.calls += 1
        return self.frame


class ScriptedDetector:
    mode = "model"

    def __init__(self, per_stop):
        self.per_stop = per_stop
        self.calls = 0

    def detect(self, frame):
        out = self.per_stop[self.calls % len(self.per_stop)]
        self.calls += 1
        return out
