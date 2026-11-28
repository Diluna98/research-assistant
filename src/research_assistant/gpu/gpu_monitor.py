from threading import Thread, Event
from time import perf_counter

from research_assistant.gpu.gpu_telemetry import read_gpu_telemetry


class GpuMonitor:

    def __init__(self, interval_s=0.5):

        if interval_s <= 0:
            raise ValueError("Sampling interval must be positive")

        self.interval_s = interval_s
        self.samples = []

        self.stop_event = Event()
        self.thread = None
        self.start_time = None
        self.error = None


    def collect(self):

        while not self.stop_event.is_set():

            try:
                sample = read_gpu_telemetry()

                sample["elapsed_s"] = round(
                    perf_counter() - self.start_time,
                    3
                )

                self.samples.append(sample)

            except Exception as error:
                self.error = error
                break

            self.stop_event.wait(self.interval_s)


    def start(self):

        if self.thread is not None:
            raise RuntimeError("Monitor already started")

        self.start_time = perf_counter()

        self.thread = Thread(
            target=self.collect,
            daemon=True
        )

        self.thread.start()


    def stop(self):

        if self.thread is None:
            raise RuntimeError("Monitor has not started")

        self.stop_event.set()
        self.thread.join()

        if self.error is not None:
            raise RuntimeError(
                "GPU telemetry collection failed"
            ) from self.error

        return self.samples