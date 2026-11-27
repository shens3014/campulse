import numpy as np

from fusion.rppg_stream import RppgStream


class SignalModel:
    def __init__(self):
        self.times = np.arange(4.0)
        self.reads = 0
        self.filters = 0

    @property
    def now(self):
        return self.times[-1]

    def bvp(self, *, start, raw):
        assert raw
        self.reads += 1
        since = self.now + start if start < 0 else start
        times = self.times[self.times >= since]
        return times * 10, times

    def process_bvp(self, raw):
        self.filters += 1
        return raw + 1

    def __exit__(self, *args):
        self.times = np.append(self.times, self.times[-1] + 1)


def test_pull_filters_one_snapshot_only_when_samples_are_new():
    stream = RppgStream(session_t0=100.0)
    model = SignalModel()
    stream._model = model
    stream._rppg_t0_abs = 100.25

    first = stream.pull_bvp()
    assert first is not None
    np.testing.assert_array_equal(first.t, [0.25, 1.25, 2.25, 3.25])
    np.testing.assert_array_equal(first.bvp_filtered, first.bvp_raw + 1)
    assert stream.pull_bvp() is None
    assert (model.reads, model.filters) == (1, 1)

    model.times = np.arange(20.0)
    delayed = stream.pull_bvp()
    assert delayed is not None
    np.testing.assert_array_equal(delayed.t, np.arange(4.0, 20.0) + 0.25)


def test_drain_includes_samples_inferred_at_shutdown():
    stream = RppgStream()
    model = SignalModel()
    stream._model = stream._ctx = model
    stream._rppg_t0_abs = 100.0
    assert stream.pull_bvp() is not None

    tail = stream.stop(drain_bvp=True)
    assert tail is not None
    np.testing.assert_array_equal(tail.t, [4.0])
    assert stream.stop(drain_bvp=True) is None
