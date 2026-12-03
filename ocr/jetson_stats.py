"""Background sampler for Jetson tegrastats: GPU load, CPU load, RAM, board power."""
import re
import shutil
import subprocess
import threading

_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_CPU = re.compile(r"CPU \[([^\]]*)\]")
_PWR = re.compile(r"VDD_IN (\d+)mW")  # total board input power


def parse(line):
    s = {}
    if m := _GPU.search(line):
        s["gpu"] = int(m.group(1))
    if m := _RAM.search(line):
        s["ram_mb"] = int(m.group(1))
    if m := _CPU.search(line):
        loads = [int(x) for x in re.findall(r"(\d+)%@", m.group(1))]
        if loads:
            s["cpu"] = sum(loads) / len(loads)
    if m := _PWR.search(line):
        s["power_w"] = int(m.group(1)) / 1000
    return s


class TegraStats:
    def __init__(self, interval_ms=200):
        self.interval_ms = interval_ms
        self.samples = []
        self._proc = None

    @property
    def available(self):
        return self._proc is not None

    def start(self):
        if not shutil.which("tegrastats"):
            print("[stats] tegrastats not found: GPU/power numbers will be blank")
            return self
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self._proc.stdout:
            if s := parse(line):
                self.samples.append(s)

    def mark(self):
        return len(self.samples)

    def latest(self):
        return self.samples[-1] if self.samples else {}

    def summary(self, since=0):
        ss = self.samples[since:]

        def mean(k):
            v = [s[k] for s in ss if k in s]
            return sum(v) / len(v) if v else None

        def peak(k):
            v = [s[k] for s in ss if k in s]
            return max(v) if v else None

        return {
            "gpu_pct": mean("gpu"),
            "cpu_pct": mean("cpu"),
            "power_w": mean("power_w"),
            "ram_peak_mb": peak("ram_mb"),
        }

    def stop(self):
        if self._proc:
            self._proc.terminate()
