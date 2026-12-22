"""Time per phase and peak memory of one advice job. See docs/softwaremetric.md.

The software metric measures the whole path, not only the model (lesson 06 p. 13). Every step of a
job therefore gets its own timer, which shows where the time goes.

    timing = Timing()
    with timing.phase("predict"):
        ...
    timing.to_dict()  # {"phases_ms": {...}, "total_ms": ..., "peak_rss_mb": ..., "cpu_s": ...}
"""

import contextlib
import json
import sys
import time
from pathlib import Path

import psutil


def peak_rss_mb() -> float:
    """The highest working memory of this process so far, in MiB.

    Linux (the container): `ru_maxrss` in KiB. Windows: `peak_wset` in bytes. macOS: `ru_maxrss` in
    bytes. The process memory, not only what Python allocates itself (tracemalloc misses the rest).
    """
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


class Timing:
    """Collects the time in milliseconds per phase. A phase that occurs twice adds up."""

    def __init__(self) -> None:
        self.phases_ms: dict[str, float] = {}
        self._start = time.perf_counter_ns()
        self._cpu_start = sum(psutil.Process().cpu_times()[:2])
        self.extra: dict = {}

    @contextlib.contextmanager
    def phase(self, name: str):
        """Measure the duration of one phase of the advice job."""
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            duration = (time.perf_counter_ns() - start) / 1e6
            self.phases_ms[name] = self.phases_ms.get(name, 0.0) + duration

    def total_ms(self) -> float:
        """The time since the start of the measurement, in ms."""
        return (time.perf_counter_ns() - self._start) / 1e6

    def to_dict(self) -> dict:
        """The measurement as a dict: phases, total, peak memory and the extra fields."""
        return {
            **self.extra,
            "phases_ms": {k: round(v, 3) for k, v in self.phases_ms.items()},
            "total_ms": round(self.total_ms(), 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "cpu_s": round(sum(psutil.Process().cpu_times()[:2]) - self._cpu_start, 4),
        }

    def write(self, path: str | Path) -> None:
        """One JSON object, so a benchmark can read it after the process has ended."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
