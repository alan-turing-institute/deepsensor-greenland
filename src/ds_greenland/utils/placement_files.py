"""Names of ``placement.py``'s output files, and what the later scripts read from them.

``placement.py`` names its outputs from one run suffix (`placement_run_suffix`):
``<output>/placement/<acq_fn>/AcqFn_<suffix>.nc`` (acquisition-function
values), ``<output>/placement/<acq_fn>/NewPlace_<suffix>.csv`` (the new
placements) and ``<output>/placement/figures/newplacements_<suffix>.jpg`` (their
map). ``placement_eval.py``, ``placement_compare.py`` and
``placement_pareto.py`` read the run's details back from those names
(`placement_run_fields`, `placement_map_file`), so the format is defined here
once, next to its parsers.
"""

import os

# Acquisition functions that use no model (the rest are "model-based").
HEURISTIC_ACQ_FNS = ("Random", "ContextDist")


def placement_run_suffix(
    acq_fn: str,
    seed: int,
    n_new: int,
    temporal_sampling_method: str,
    temporal_sampling_every: int,
    search_resolution: int,
    weights: str,
) -> str:
    """Build the suffix that names one ``placement.py`` run's output files.

    Parameters
    ----------
    acq_fn : str
        Acquisition function's class name, e.g. ``"ContextDist"``.
    seed : int
        The run's random seed.
    n_new : int
        Number of new placements searched for.
    temporal_sampling_method : str
        Date sampling method, e.g. ``"seasonal"``.
    temporal_sampling_every : int
        Date sampling stride.
    search_resolution : int
        Search-grid coarsening factor.
    weights : str
        Checkpoint name without its extension, e.g. ``"best-weights-stnval"``.

    Returns
    -------
    str
        ``<acq_fn>_seed<seed>_<n_new>-iter_s<method>_e<every>_sr<resolution>_<weights>``.

    """
    return (
        f"{acq_fn}_seed{seed}_{n_new}-iter_s{temporal_sampling_method}"
        f"_e{temporal_sampling_every}_sr{search_resolution}_{weights}"
    )


def placement_run_fields(placement_file: str) -> dict[str, str | int | bool | None]:
    """Describe the placement run behind one of ``placement.py``'s output files.

    Parsed from its file name, ``<prefix>_<acq_fn>[_seed<seed>]_<...>.<ext>``
    (e.g. ``NewPlace_…csv`` or ``AcqFn_…nc``; older files have no
    ``_seed<seed>`` part), for grouping and filtering runs.

    Parameters
    ----------
    placement_file : str
        Path to the file.

    Returns
    -------
    dict[str, str | int | bool | None]
        ``"acq_fn"``: the acquisition function; ``"seed"``: its seed, or None
        if the name has none; ``"method_type"``: ``"heuristic"`` (for
        `HEURISTIC_ACQ_FNS`) or ``"model-based"``; ``"oracle"``: whether it is
        an oracle (uses the true field) acquisition function.

    """
    stem = os.path.splitext(os.path.basename(placement_file))[0]
    tokens = stem.split("_")
    acq_fn = tokens[1]
    seed = next(
        (int(t[4:]) for t in tokens[2:] if t.startswith("seed") and t[4:].isdigit()),
        None,
    )
    return {
        "acq_fn": acq_fn,
        "seed": seed,
        "method_type": "heuristic" if acq_fn in HEURISTIC_ACQ_FNS else "model-based",
        "oracle": acq_fn.startswith("Oracle"),
    }


def placement_map_file(newplace_file: str) -> str:
    """Path of ``placement.py``'s map figure for a new-placements CSV.

    ``placement.py`` writes ``<output>/placement/<acq_fn>/NewPlace_<suffix>.csv``
    and the matching acquisition-function map with the new and existing
    stations to ``<output>/placement/figures/newplacements_<suffix>.jpg``.

    Parameters
    ----------
    newplace_file : str
        Path to the CSV, in ``placement.py``'s output layout.

    Returns
    -------
    str
        Path the map figure would be at (not checked to exist).

    """
    suffix = os.path.basename(newplace_file).removeprefix("NewPlace_")
    suffix = suffix.removesuffix(".csv")
    placement_dir = os.path.dirname(os.path.dirname(newplace_file))
    return os.path.join(placement_dir, "figures", f"newplacements_{suffix}.jpg")
