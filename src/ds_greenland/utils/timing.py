"""Timing helpers for logging how long each stage of a run takes."""

import time

import torch


class StageTimer:
    """Time consecutive stages of a run, e.g. the parts of a training epoch.

    Each `lap` adds the time since the previous lap (or since the timer was
    created) to a stage name. CUDA work runs asynchronously, so the GPU is
    synchronised at each lap; otherwise a stage's GPU time would be counted in
    whichever later stage first waits for it.

    Attributes
    ----------
    timings : dict[str, float]
        Seconds taken by each stage, in the order they were first recorded.

    """

    def __init__(self) -> None:
        """Start timing the first stage."""
        self.timings: dict[str, float] = {}
        self._last = self._now()

    @staticmethod
    def _now() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def lap(self, stage: str) -> None:
        """Add the time since the previous lap to `stage`.

        A stage lapped more than once (e.g. inside a loop) accumulates its
        total time.

        Parameters
        ----------
        stage : str
            Name of the stage that just finished.

        """
        now = self._now()
        self.timings[stage] = self.timings.get(stage, 0.0) + now - self._last
        self._last = now

    def summary(self) -> str:
        """Format the timings for logging.

        Returns
        -------
        str
            ``"stage seconds"`` pairs, e.g. ``"load_data 12.3, predict 45.6"``.

        """
        return ", ".join(
            f"{stage} {seconds:.1f}" for stage, seconds in self.timings.items()
        )
