"""Runtime and sampled process resident memory."""

from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import psutil


@contextmanager
def measure(rows, **key):
    process = psutil.Process()
    initial = process.memory_info().rss
    peak = [initial]
    stop = Event()

    def sample():
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    start = perf_counter()
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        peak[0] = max(peak[0], process.memory_info().rss)
        rows.append(dict(
            **key, seconds=perf_counter() - start, rss_start_mib=initial / 2**20,
            rss_peak_mib=peak[0] / 2**20,
            rss_increase_mib=(peak[0] - initial) / 2**20,
        ))
