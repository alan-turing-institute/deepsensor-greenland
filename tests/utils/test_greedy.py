import os
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from deepsensor.active_learning.acquisition_fns import ContextDist, MeanStddev
from deepsensor.data.task import Task
from deepsensor.model import ConvNP

from ds_greenland.utils.greedy import ResumableGreedyAlgorithm, checkpoint_file


class _CountingMeanStddev(MeanStddev):
    """`MeanStddev` that counts its calls and can fail on a given call."""

    def __init__(self, *args: Any, fail_on_call: int | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.n_calls = 0
        self.fail_on_call = fail_on_call

    def __call__(self, task: Task) -> float:
        self.n_calls += 1
        if self.n_calls == self.fail_on_call:
            raise RuntimeError("simulated interruption")
        return super().__call__(task)


@pytest.fixture(scope="module")
def setup(tiny_dp_and_task_loader):
    """Build a tiny untrained ConvNP, its search/target grid and two tasks."""
    data_processor, task_loader, dates = tiny_dp_and_task_loader
    model = ConvNP(data_processor, task_loader, unet_channels=(4, 4), verbose=False)
    grid = xr.DataArray(
        np.ones((5, 5), dtype=bool),
        coords={"lat": np.linspace(0, 1, 5), "lon": np.linspace(0, 1, 5)},
        dims=("lat", "lon"),
    )
    X_c = data_processor.map_coord_array(np.array([[0.0, 1.0], [0.0, 1.0]]))
    tasks = task_loader(list(dates[:2]), context_sampling=X_c)
    return model, grid, tasks


def _greedy(setup, n_new, checkpoint_dir=None, meta=None):
    model, grid, _ = setup
    return ResumableGreedyAlgorithm(
        model=model,
        X_s=grid,
        X_t=grid,
        N_new_context=n_new,
        checkpoint_dir=checkpoint_dir,
        checkpoint_meta=meta,
    )


def _run(setup, n_new, checkpoint_dir=None, meta=None, acq_fn=None):
    model, _, tasks = setup
    greedy = _greedy(setup, n_new, checkpoint_dir, meta)
    X_new_df, acq_ds = greedy(acq_fn or MeanStddev(model), tasks)
    return greedy, X_new_df, acq_ds


def _assert_same_search(result, expected):
    _, X_new_df, acq_ds = result
    _, X_new_expected, acq_expected = expected
    pd.testing.assert_frame_equal(
        X_new_df.astype(float), X_new_expected.astype(float), check_names=False
    )
    xr.testing.assert_allclose(acq_ds, acq_expected)


class TestResumableGreedyAlgorithm:
    def test_without_checkpoint_dir_matches_greedy(self, setup, tmp_path):
        uninterrupted = _run(setup, 3)
        checkpointed = _run(setup, 3, str(tmp_path))

        _assert_same_search(checkpointed, uninterrupted)
        assert uninterrupted[0].n_resumed == 0
        assert checkpointed[0].n_resumed == 0
        assert all(os.path.exists(checkpoint_file(str(tmp_path), i)) for i in range(3))

    def test_resumes_after_interruption(self, setup, tmp_path):
        model, _grid, tasks = setup
        uninterrupted = _run(setup, 3)

        # Each iteration scores 2 tasks x 25 search points; fail mid-iteration 2.
        failing = _CountingMeanStddev(model, fail_on_call=2 * 50 + 10)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            _greedy(setup, 3, str(tmp_path))(failing, tasks)
        assert os.path.exists(checkpoint_file(str(tmp_path), 1))
        assert not os.path.exists(checkpoint_file(str(tmp_path), 2))

        counting = _CountingMeanStddev(model)
        resumed = _run(setup, 3, str(tmp_path), acq_fn=counting)

        _assert_same_search(resumed, uninterrupted)
        assert resumed[0].n_resumed == 2
        assert counting.n_calls == 50  # only the last iteration was searched

    def test_extends_to_more_placements(self, setup, tmp_path):
        _run(setup, 2, str(tmp_path))
        extended = _run(setup, 4, str(tmp_path))

        _assert_same_search(extended, _run(setup, 4))
        assert extended[0].n_resumed == 2

    def test_fewer_placements_take_the_first_ones(self, setup, tmp_path):
        model, _, _ = setup
        _run(setup, 3, str(tmp_path))
        counting = _CountingMeanStddev(model)
        shorter = _run(setup, 2, str(tmp_path), acq_fn=counting)

        _assert_same_search(shorter, _run(setup, 2))
        assert shorter[0].n_resumed == 2
        assert counting.n_calls == 0

    def test_mismatched_meta_raises(self, setup, tmp_path):
        _run(setup, 2, str(tmp_path), meta={"run_ref": "a/b/run1"})

        with pytest.raises(ValueError, match="run_ref"):
            _run(setup, 2, str(tmp_path), meta={"run_ref": "a/b/run2"})

    def test_different_dates_raise(self, setup, tmp_path):
        model, _, tasks = setup
        _run(setup, 2, str(tmp_path))

        with pytest.raises(ValueError, match="dates or search grid"):
            _greedy(setup, 2, str(tmp_path))(MeanStddev(model), tasks[:1])

    def test_parallel_acquisition_function_not_checkpointed(self, setup, tmp_path):
        _run(setup, 2, str(tmp_path), acq_fn=ContextDist())

        assert os.listdir(tmp_path) == []
