"""Phase 4 add-on: GPU energy readings through NVML (the library nvidia-smi uses), with no extra Python package.

  meter = Meter()                  # finds the GPU this process uses (by UUID, then PCI bus id, then index)
  e0 = meter.energy_mj()           # board energy counter since driver load, millijoules (Volta and newer)
  ...work...
  joules = (meter.energy_mj() - e0) / 1000

A background Sampler also reads instantaneous power every 50 ms, as a cross-check and to give mean/peak watts.
If NVML is missing (CPU machine), Meter.ok is False and every reading is None; callers record that and carry on.
"""
import ctypes
import os
import subprocess
import threading
import time

NVML_SUCCESS = 0
NVML_CLOCK_SM = 1
NVML_TEMPERATURE_GPU = 0


class Meter:
    def __init__(self, torch_device=0):
        self.ok, self.error, self.lib, self.handle, self.uuid = False, None, None, None, None
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            self._call("nvmlInit_v2")
            self.handle = self._find(torch_device)
            self.uuid = self._string("nvmlDeviceGetUUID")
            self.ok = True
            self.energy_counter = self.energy_mj() is not None
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            self.energy_counter = False

    # ---- low level ----
    def _call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"{name} failed with NVML code {rc}")

    def _string(self, name):
        buf = ctypes.create_string_buffer(96)
        self._call(name, self.handle, buf, ctypes.c_uint(96))
        return buf.value.decode()

    def _uint(self, name, *extra):
        v = ctypes.c_uint()
        try:
            self._call(name, self.handle, *extra, ctypes.byref(v))
        except Exception:  # noqa: BLE001
            return None
        return v.value

    def _find(self, torch_device):
        h = ctypes.c_void_p()
        tried = []
        try:
            import torch
            props = torch.cuda.get_device_properties(torch_device)
            uuid = getattr(props, "uuid", None)
            if uuid is not None:
                s = str(uuid)
                for cand in (s if s.startswith("GPU-") else "GPU-" + s, s):
                    if self.lib.nvmlDeviceGetHandleByUUID(cand.encode(), ctypes.byref(h)) == NVML_SUCCESS:
                        return h
                tried.append("uuid")
            bus = getattr(props, "pci_bus_id", None)
            if bus is not None:
                pci = "%08x:%02x:%02x.0" % (getattr(props, "pci_domain_id", 0), bus, getattr(props, "pci_device_id", 0))
                if self.lib.nvmlDeviceGetHandleByPciBusId_v2(pci.encode(), ctypes.byref(h)) == NVML_SUCCESS:
                    return h
                tried.append("pci " + pci)
        except Exception as exc:  # noqa: BLE001
            tried.append(f"torch props: {exc}")
        count = ctypes.c_uint()
        self._call("nvmlDeviceGetCount_v2", ctypes.byref(count))
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        index = 0 if count.value == 1 else (int(vis) if vis.isdigit() else None)
        if index is None:
            raise RuntimeError(f"cannot tell which of {count.value} GPUs is ours (tried {tried})")
        self._call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(index), ctypes.byref(h))
        return h

    # ---- readings ----
    def energy_mj(self):
        if self.lib is None or self.handle is None:
            return None
        v = ctypes.c_ulonglong()
        if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(v)) != NVML_SUCCESS:
            return None
        return v.value

    def power_w(self):
        mw = self._uint("nvmlDeviceGetPowerUsage") if self.ok else None
        return None if mw is None else mw / 1000

    def state(self):
        """Temperature, SM clock, power limit: recorded with every measurement (clocks are not locked)."""
        if not self.ok:
            return {}
        limit = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        return dict(temp_c=self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(NVML_TEMPERATURE_GPU)),
                    sm_clock_mhz=self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(NVML_CLOCK_SM)),
                    power_limit_w=None if limit is None else limit / 1000)

    def info(self):
        out = dict(nvml_ok=self.ok, nvml_error=self.error, energy_counter=self.energy_counter, uuid=self.uuid)
        if self.ok:
            out["name"] = self._string("nvmlDeviceGetName")
            out.update(self.state())
        return out

    def other_processes(self):
        """Compute processes on our GPU other than this one (another job would add its power to our reading)."""
        if not self.ok or not self.uuid:
            return None
        try:
            txt = subprocess.run(["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid,process_name,used_memory",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        except Exception:  # noqa: BLE001
            return None
        me = str(os.getpid())
        return [line.strip() for line in txt.splitlines() if line.strip() and line.split(",")[0].strip() != me]


class Sampler:
    """Reads power every `period` seconds on a thread between start() and stop(); returns mean/peak/count."""

    def __init__(self, meter, period=0.05):
        self.meter, self.period, self.samples, self._stop, self._t = meter, period, [], threading.Event(), None

    def _run(self):
        while not self._stop.is_set():
            p = self.meter.power_w()
            if p is not None:
                self.samples.append(p)
            time.sleep(self.period)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        if self._t is not None:
            self._t.join()
        s = self.samples
        if not s:
            return dict(power_samples=0, sampled_mean_w=None, sampled_peak_w=None)
        return dict(power_samples=len(s), sampled_mean_w=sum(s) / len(s), sampled_peak_w=max(s))


def measure(meter, fn, sync):
    """Run fn() between two energy readings. Returns dict(seconds, energy_j, energy_source, sampler stats)."""
    sampler = Sampler(meter).start()
    sync()
    e0, t0 = meter.energy_mj(), time.perf_counter()
    fn()
    sync()
    t1, e1 = time.perf_counter(), meter.energy_mj()
    stats = sampler.stop()
    seconds = t1 - t0
    if e0 is not None and e1 is not None:
        energy, source = (e1 - e0) / 1000, "nvml_energy_counter"
    elif stats["sampled_mean_w"] is not None:
        energy, source = stats["sampled_mean_w"] * seconds, "sampled_power"
    else:
        energy, source = None, "none"
    return dict(seconds=seconds, energy_j=energy, energy_source=source, **stats)


def idle(meter, seconds, sync):
    """Board power with nothing running (the floor every format pays): energy over `seconds` of sleep."""
    r = measure(meter, lambda: time.sleep(seconds), sync)
    r["idle_w"] = None if r["energy_j"] is None else r["energy_j"] / r["seconds"]
    return r
