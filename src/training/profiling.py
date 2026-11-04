"""--profile support: GPU utilisation sampling and data-loader wait accounting. No GPU sync involved."""
from __future__ import annotations

import subprocess
import threading
import time


class GpuUtilSampler:
    """Polls GPU utilisation (%) and memory in a background thread (pynvml if present, else nvidia-smi)."""

    def __init__(self, interval: float = 0.5, index: int = 0):
        self.interval, self.index = interval, index
        self.samples: list[float] = []
        self.mem_mib: list[float] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._nvml = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(index))
        except Exception:  # noqa: BLE001
            self._nvml = None

    def _poll(self):
        if self._nvml:
            nv, h = self._nvml
            u = nv.nvmlDeviceGetUtilizationRates(h)
            m = nv.nvmlDeviceGetMemoryInfo(h)
            return float(u.gpu), m.used / 2**20
        out = subprocess.run(["nvidia-smi", f"--id={self.index}", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        a, b = out.stdout.strip().split(",")
        return float(a), float(b)

    def _run(self):
        while not self._stop.is_set():
            try:
                u, m = self._poll()
                self.samples.append(u)
                self.mem_mib.append(m)
            except Exception:  # noqa: BLE001 - profiling must never break training
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._t.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=2)
        s = self.samples
        return {"n_samples": len(s), "gpu_util_mean_pct": (sum(s) / len(s)) if s else None,
                "gpu_util_min_pct": min(s) if s else None, "gpu_mem_max_mib": max(self.mem_mib) if self.mem_mib else None}


class WaitTimer:
    """Accumulates host time spent blocked in ``next(loader)`` (data wait) vs total wall time."""

    def __init__(self):
        self.wait = 0.0
        self.t0 = time.perf_counter()
        self.batches = 0

    def timed_next(self, it):
        t = time.perf_counter()
        b = next(it)
        self.wait += time.perf_counter() - t
        self.batches += 1
        return b

    def summary(self, images_per_batch: int) -> dict:
        wall = time.perf_counter() - self.t0
        return {"wall_sec": wall, "data_wait_sec": self.wait, "data_wait_frac": self.wait / max(wall, 1e-9),
                "images_per_sec": self.batches * images_per_batch / max(wall, 1e-9)}


def data_bound_verdict(wait_frac: float, gpu_util_mean: float | None, wait_thresh: float = 0.10) -> str:
    """Text only. We never change the pipeline automatically: a fix is proposed first."""
    if wait_frac > wait_thresh or (gpu_util_mean is not None and gpu_util_mean < 70.0):
        return ("DATA-BOUND (or GPU under-fed): data wait is "
                f"{wait_frac * 100:.1f}% of wall time, mean GPU util {gpu_util_mean}. "
                "PROPOSED FIXES (not implemented, need owner approval): (1) raise data.num_workers, "
                "(2) move preprocess_mode ops (ben_graham/clahe) to the GPU, (3) keep the hot train cache in RAM "
                "(np.load without mmap_mode) if free RAM allows, (4) store the cache on a faster disk.")
    return f"NOT data-bound: data wait {wait_frac * 100:.1f}% of wall time, mean GPU util {gpu_util_mean}."

