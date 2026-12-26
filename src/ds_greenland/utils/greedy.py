"""A `GreedyAlgorithm` that saves each greedy iteration and can resume from them.

deepsensor's `GreedyAlgorithm` proposes all ``N_new_context`` placements in one
call and only returns them at the end, so a long sequential search that is
interrupted loses every iteration it finished. `ResumableGreedyAlgorithm`
writes each iteration's chosen search point and acquisition-function map to a
checkpoint directory as soon as it is chosen, and on the next call replays the
iterations already there instead of searching again.

Greedy is fully determined by the points already chosen, so a resumed search
gives the same placements as an uninterrupted one. The replay happens inside
deepsensor's own ``__call__`` loop (only ``_single_greedy_iteration`` is
overridden), so the infill values given to the new points are still computed
once, from the original tasks, exactly as in an uninterrupted run. For the same
reason a checkpoint directory can be reused with a larger ``N_new_context`` to
extend a search, or a smaller one to take its first placements.
"""

import logging
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import xarray as xr
from deepsensor.active_learning.acquisition_fns import (
    AcquisitionFunction,
    AcquisitionFunctionParallel,
)
from deepsensor.active_learning.algorithms import GreedyAlgorithm

logger = logging.getLogger(__name__)

# Netcdf attributes of a checkpoint that aren't part of its caller's metadata.
BEST_IDX_ATTR = "best_idx"
BEST_X_ATTR = "best_x"


def checkpoint_file(checkpoint_dir: str, iteration: int) -> str:
    """Path of one greedy iteration's checkpoint.

    Parameters
    ----------
    checkpoint_dir : str
        The search's checkpoint directory.
    iteration : int
        Greedy iteration, counted from 0.

    Returns
    -------
    str
        ``<checkpoint_dir>/iter_<iteration, 4 digits>.nc``.

    """
    return os.path.join(checkpoint_dir, f"iter_{iteration:04d}.nc")


class ResumableGreedyAlgorithm(GreedyAlgorithm):
    """deepsensor's `GreedyAlgorithm`, checkpointed after every iteration.

    Takes `GreedyAlgorithm`'s arguments plus `checkpoint_dir` and
    `checkpoint_meta`. Only sequential acquisition functions are checkpointed:
    parallel ones (`AcquisitionFunctionParallel`, e.g. ``ContextDist``,
    ``Stddev``, ``Random``) cost one prediction per task per iteration, and
    ``Random`` draws from its own random state each iteration, so replaying
    saved iterations would change its later draws.

    Parameters
    ----------
    *args : Any
        Passed on to `GreedyAlgorithm`.
    checkpoint_dir : str | None
        Directory for the per-iteration checkpoints (created if missing).
        ``None`` turns checkpointing off.
    checkpoint_meta : Mapping[str, Any] | None
        Settings that must match for a saved iteration to be reused (e.g. the
        model run, dates, target grid), saved with every iteration as strings
        and compared on resume. The search grid, dates and chosen point are
        always checked as well.
    **kwargs : Any
        Passed on to `GreedyAlgorithm`.

    Attributes
    ----------
    n_resumed : int
        How many iterations the last call replayed from checkpoints.

    """

    def __init__(
        self,
        *args: Any,
        checkpoint_dir: str | None = None,
        checkpoint_meta: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_meta = {k: str(v) for k, v in (checkpoint_meta or {}).items()}
        self.n_resumed = 0
        self._checkpointing = False

    def __call__(
        self, acquisition_fn: AcquisitionFunction, *args: Any, **kwargs: Any
    ) -> Any:
        """Run `GreedyAlgorithm.__call__`, resuming from and saving checkpoints.

        Parameters
        ----------
        acquisition_fn : AcquisitionFunction
            The acquisition function to optimise.
        *args : Any
            Passed on to `GreedyAlgorithm.__call__` (``tasks``, ``diff``).
        **kwargs : Any
            Passed on to `GreedyAlgorithm.__call__`.

        Returns
        -------
        tuple[pandas.DataFrame, xarray.DataArray]
            The proposed placements and the acquisition-function values, as
            `GreedyAlgorithm.__call__` returns them.

        Raises
        ------
        ValueError
            If a saved iteration doesn't match this search (see
            `checkpoint_meta`).

        """
        self.n_resumed = 0
        self._checkpointing = self.checkpoint_dir is not None and not isinstance(
            acquisition_fn, AcquisitionFunctionParallel
        )
        if self.checkpoint_dir is not None and not self._checkpointing:
            logger.info(
                "Not checkpointing %s: parallel acquisition functions aren't "
                "checkpointed.",
                type(acquisition_fn).__name__,
            )
        if self._checkpointing:
            os.makedirs(str(self.checkpoint_dir), exist_ok=True)
        result = super().__call__(acquisition_fn, *args, **kwargs)
        if self.n_resumed:
            logger.info(
                "Resumed %d of %d greedy iterations from %s.",
                self.n_resumed,
                self.N_new_context,
                self.checkpoint_dir,
            )
        return result

    def _single_greedy_iteration(self, acquisition_fn: AcquisitionFunction) -> Any:
        """Replay this iteration from its checkpoint, or search and save it.

        Parameters
        ----------
        acquisition_fn : AcquisitionFunction
            The acquisition function being optimised.

        Returns
        -------
        numpy.ndarray
            The chosen search point, normalised, shape ``(2, 1)``.

        """
        if not self._checkpointing:
            return super()._single_greedy_iteration(acquisition_fn)

        path = checkpoint_file(str(self.checkpoint_dir), self.iteration)
        # Only replay an unbroken run of saved iterations from the start.
        if self.n_resumed == self.iteration and os.path.exists(path):
            best_x_query = self._replay(path)
            self.n_resumed += 1
            return best_x_query

        best_x_query = super()._single_greedy_iteration(acquisition_fn)
        self._save(path, best_x_query)
        return best_x_query

    def _save(self, path: str, best_x_query: np.ndarray) -> None:
        """Write this iteration's chosen point and acquisition map to `path`."""
        da = self.acquisition_fn_ds.sel(iteration=self.iteration, drop=True).copy()
        da.attrs = {
            **self.checkpoint_meta,
            BEST_IDX_ATTR: int(self.best_idxs_all[-1]),
            BEST_X_ATTR: np.asarray(best_x_query, dtype=float).ravel(),
        }
        # Write then rename, so an interrupted write never leaves a partial
        # checkpoint that a later run would try to replay.
        tmp_path = f"{path}.tmp"
        da.to_netcdf(tmp_path)
        os.replace(tmp_path, path)
        logger.info("Saved greedy iteration %d to %s", self.iteration, path)

    def _replay(self, path: str) -> np.ndarray:
        """Restore this iteration's state from the checkpoint at `path`."""
        with xr.open_dataarray(path) as saved:
            saved = saved.load()
        current = self.acquisition_fn_ds.sel(iteration=self.iteration, drop=True)
        self._check_checkpoint(path, saved, current)

        best_idx = int(saved.attrs[BEST_IDX_ATTR])
        best_x_query = self.X_s_arr[:, best_idx : best_idx + 1]
        self.acquisition_fn_ds.loc[self.iteration] = saved.transpose(
            *current.dims
        ).values
        self.best_idxs_all.append(best_idx)
        self.X_new.append(best_x_query)

        if self.pbar is not None:
            self.pbar.update(self.pbar.total // self.N_new_context)
        logger.info("Replayed greedy iteration %d from %s", self.iteration, path)
        return best_x_query

    def _check_checkpoint(
        self, path: str, saved: xr.DataArray, current: xr.DataArray
    ) -> None:
        """Raise if the checkpoint at `path` was saved by a different search."""
        problems = [
            f"{key}: saved {saved.attrs.get(key)!r}, now {value!r}"
            for key, value in self.checkpoint_meta.items()
            if str(saved.attrs.get(key)) != value
        ]
        if set(saved.dims) != set(current.dims) or any(
            not np.array_equal(saved[dim].values, current[dim].values)
            for dim in current.dims
        ):
            problems.append("its dates or search grid differ")
        best_idx = int(saved.attrs[BEST_IDX_ATTR])
        if not 0 <= best_idx < self.X_s_arr.shape[-1] or not np.allclose(
            self.X_s_arr[:, best_idx], np.atleast_1d(saved.attrs[BEST_X_ATTR])
        ):
            problems.append("its chosen point isn't at the same search-grid index")
        if problems:
            raise ValueError(
                f"Checkpoint {path} doesn't match this search ("
                + "; ".join(problems)
                + "). Remove its directory or use another one to start afresh."
            )
