"""Phase 4 add-on: the NVML energy helper degrades cleanly without a GPU, and measure() does the arithmetic right."""
import time

from kvstudy import energy


def test_meter_without_nvml_is_safe():
    m = energy.Meter()
    if not m.ok:                       # CPU machine: every reading is None, nothing raises
        assert m.energy_mj() is None and m.power_w() is None and m.state() == {} and m.other_processes() is None


class Fake(energy.Meter):
    def __init__(self):
        self.ok, self.lib, self.handle, self.t0 = True, None, None, time.perf_counter()

    def energy_mj(self):
        return int((time.perf_counter() - self.t0) * 200_000)   # 200 W

    def power_w(self):
        return 200.0


def test_measure_uses_the_energy_counter():
    r = energy.measure(Fake(), lambda: time.sleep(0.3), lambda: None)
    assert r["energy_source"] == "nvml_energy_counter"
    assert abs(r["energy_j"] / r["seconds"] - 200) < 5
    assert r["sampled_mean_w"] == 200.0


def test_idle_reports_watts():
    r = energy.idle(Fake(), 0.2, lambda: None)
    assert abs(r["idle_w"] - 200) < 5
