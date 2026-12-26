# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`deepsensor-greenland` — sensor placement to aid location planning in GIANT, built on top of
[DeepSensor](https://github.com/alan-turing-institute/deepsensor) (ConvNP models) and PyTorch.
It trains spatial-interpolation models on gridded climate reanalysis/RCM data (CARRA2, HIRHAM5)
plus in-situ station observations, then uses the trained model to run active-learning searches
for new sensor placements and to run inference/export.

## Commands

Dependency management uses [uv](https://docs.astral.sh/uv/); the project is Python 3.11+.

```bash
uv sync                              # install package + dev/test/lint groups, editable
uv run pytest                        # run tests
uv run pytest --cov=ds_greenland         # run tests with coverage
uv run pytest tests/path/to/test.py::[TestClass::]test_name   # run a single test
uv run mypy                          # type check src/ds_greenland and tests (see [tool.mypy] in pyproject.toml)
uv run pre-commit run --all-files    # ruff lint + format + generic hooks (same as CI)
uv run ruff check src --fix          # lint only
uv run ruff format src               # format only
uv build                             # verify the package builds
```

Adding dependencies: `uv add <package>` (runtime), `uv add --group dev|test|lint <package>`.
`uv.lock` is committed; run `uv lock` after changing dependencies (CI checks it's up to date via
`uv sync --locked`).

CI (`.github/workflows/ci.yml`) runs three jobs on every push/PR: `pre-commit run --all-files`,
`mypy`, and `pytest` across Python 3.11/3.12/3.13 (coverage uploaded from the 3.13 run). Tests live
under `tests/`, mirroring the `src/ds_greenland/` layout (`tests/data/`, `tests/models/`,
`tests/utils/`) — new code should come with tests there.

Running the actual training/inference/placement scripts requires access to the data referenced in
the composed config (see `data.data_path`, `data.station_locations_file`, etc.) — these are not
part of the repo and are not available in most dev environments. Each script is a
[Hydra](https://hydra.cc/) entry point; run it with no arguments for the default experiment
(`uv run src/ds_greenland/scripts/interpolation.py`), override the experiment with
`experiment=<name>` (e.g. `experiment=hirham5zarr`), or override any individual value with
`key=value` (e.g. `training.num_epochs=5`). See "Configuration" below for how the config tree is
organized, `--help` for the full composed config and available experiments, or `--cfg job` to
print the resolved config without running anything.

## Architecture

The package (`src/ds_greenland/`) is organized as a pipeline: **data loading → DeepSensor
model/training → scripts that drive training, inference, and sensor placement.**

### Data loading (`data/dataloader.py`)

`BaseDataLoader` and its subclasses `CARRA2DataLoader`, `HIRHAM5DataLoader`,
`HIRHAM5ZarrDataLoader` (one per data source) are the entry point for every script. Each subclass
implements `load_ds()` (raw gridded dataset), `load_aux_ds()` (auxiliary/land-sea-mask data,
e.g. BedMachine at a given resolution), `load_basin()`, and `get_dataproc_taskload()`, which wires
a loaded dataset into a DeepSensor `DataProcessor` (normalization) and `TaskLoader` (context/target
sampling) — this triple (`dataset, data_processor, task_loader`) is what every downstream script
consumes. Which subclass to instantiate is selected at runtime from `config["data"]["source"]`
(`"carra2"`, `"hirham5"`, `"hirham5zarr"`) — this three-way branch is duplicated verbatim across
`scripts/interpolation.py`, `scripts/inference.py`, `scripts/placement.py`, and
`scripts/placement_eval.py`.

The HIRHAM5 Zarr stores are written in chunks of 2048 days × every land point (`save_chunks` in
`configs/hirham5_create_basefile.yaml`), so per-date reads are expensive: a lazily built task
re-reads and decompresses those chunks (~80 s per task). `HIRHAM5ZarrDataLoader` therefore opens
them via `open_hirham5_store` in `HIRHAM5_ZARR_CHUNKS` (256-day pieces, all of `z` — measured
fastest; see the comment there), and with `dataloader.load_into_memory` (on in `hirham5zarr.yaml`)
`get_dataproc_taskload` loads the task loader's selected dates into memory once. This matters when
a fitted `DataProcessor` is passed in (`transfer.py`, `inference.py`, `placement.py`): fitting a
new one already loads the data it fits on, since DeepSensor's `DataProcessor` calls `.load()` to
compute statistics.

### Model (`models/model.py`)

`DeepSensorModel` wraps a DeepSensor `ConvNP`, built from a `DataProcessor` + `TaskLoader` and a
`config["model"]` dict (architecture: `unet_channels`, `unet_kernels`, `likelihood`,
`num_basis_functions`, ...). It only handles model construction/parameter counting; actual
training and prediction logic live elsewhere (`training/trainer.py`, `utils/model.py`) and largely
bypass this wrapper by calling the underlying `ConvNP` directly. `build_model` builds an
`MDNZIGammaConvNP` (extra `p_zero`/`occurrence_entropy`/... methods) for the likelihoods in
`models/mdn.py`'s `ZERO_INFLATED_LIKELIHOODS`, and deepsensor's `ConvNP` otherwise. The exception
to bypassing the wrapper is checkpoints:
always save/load weights with `DeepSensorModel.save_model`/`load_model`, never
`torch.save(model.model.state_dict())`. `models/film.py`'s FiLM adapters (used by `transfer.py`'s
`method: film`) add parameters to the UNet, and `save_model` folds them into the convolutions they
follow (`folded_state_dict`), so every checkpoint stays a plain `ConvNP` state dict that a model
rebuilt from `model_config.json` (`inference.py`, `placement.py`, chained transfers) can load.

### Training (`training/trainer.py`, `utils/training.py`)

`Trainer` owns the training loop: optimizer creation, W&B run setup/resume, the `train()` loop
(loss computation, checkpointing to `local_save_dir`, LR scheduling, early stopping, periodic
validation against both the gridded truth and held-out stations, and W&B logging of maps/charts).
`utils/training.py` provides the `TaskStreamDataset` / `GapFillTaskStreamDataset`
(`IterableDataset[Task]`) that turn a date range + sampling strategy (`train_sampling`:
`"default"`, `"stn_obs"`, `"land_obs"`, `"mixed_obs"`) into a stream of DeepSensor `Task`s, plus
`task_collate_fn` for batching them.

### Sampling & geospatial helpers (`utils/data.py`)

Pure functions used across data loading, training, and scripts: sampling context-set locations
(`sample_land_locations`, `sample_station_locations`, `mixed_sampling_strategy`), time-covariate
construction (`construct_circ_and_linear_time_ds`), and geospatial matching (`find_lon_lat`,
`find_xy_for_points`, `points_in_polygons`, `load_greenland_shape`). Several of these (marked with
a `# source:` comment) are ported from
[eschlager/MeltEmulation](https://github.com/eschlager/MeltEmulation).

### W&B helpers (`utils/wandb_utils.py`)

W&B code shared between training and the scripts that load a trained model:
`wandb_enabled`/`init_wandb_run` (used by `scripts/interpolation.py` and `Trainer._init_wandb`)
start a run from `config["logging"]["wandb"]`; `fetch_run_files` (local `wandb/run*<id>/files`
cache, else download) and `load_wandb_model` are used by `inference.py`, `placement.py` and
`placement_eval.py`. `load_wandb_model` rebuilds the model through `DeepSensorModel` from the whole
saved `model_config.json` (after `models/model.py`'s `check_task_loader_compatible`), so settings
DeepSensor would otherwise re-infer from the data (`internal_density`, encoder/decoder scales) keep
their trained values. Don't go back to passing a hand-picked subset of keys.
Evaluation runs go in their own W&B project, linked to the training run both ways:
`init_eval_run` starts one grouped under the training run's id (training run path/URL in its
config and notes), and `link_eval_run_to_source` writes `<job_type>/<eval run id>` → its URL into
the training run's summary (best-effort: without write access to the training project it logs a
warning instead of failing the evaluation). `inference.py` and `placement_eval.py` use
both, behind `inference.log_wandb` / `placement_eval.log_wandb` (job types `inference` /
`placement_eval`; by default in the `turing-giant` entity's `present-eval` / `placement-eval`
projects respectively).
`MODEL_CONFIG_FILE`/`DATA_PROCESSOR_CONFIG_FILE`/`RUN_CONFIG_FILE` name the files `Trainer` writes to each run and
the loaders read back — use these constants rather than the literal filenames. Training-loop-specific
W&B code (resume, `wandb.watch`, checkpoint saves, metric/map logging) stays in `Trainer`.

### Scripts (`scripts/`) — the runnable entry points

- **`interpolation.py`**: trains a spatial-interpolation model end-to-end (build data
  loader → sample train/val dates → build task streams → build model → `Trainer.train()`).
- **`inference.py`**: loads a trained model from a W&B run (`fetch_run_files` /
  `load_wandb_model` from `utils/wandb_utils.py`) and runs/export predictions (`export_zarr`),
  computing RMSE/MAE/mean std against the gridded truth (`utils/metrics.py`'s
  `compute_grid_metrics`, same definitions as `placement_eval.py`) and, if
  `inference.log_wandb`, logging them (plus plots) to a linked W&B evaluation run in
  `inference.wandb_project`. With `inference.plot` on a HIRHAM5 source it also builds
  the melt figures (`melt_evaluation_figures`: per-cell RMSE/MAE/std maps,
  true/predicted/residual/std maps for each of `inference.map_dates` — snapped to the
  nearest predicted calendar day by `snap_map_dates` — and for the whole period, a
  hexbin parity plot and, for the zero-inflated Gamma likelihoods, a Q-Q plot of
  `predictive_draws` against the truth) plus true/predicted melt totals in Gt; `to_geographic_grid` first
  renames the loader's `lon`/`lat` dims back to `x`/`y` and attaches real 2D lon/lat
  (from `coords_only.zarr` for `hirham5zarr`, from EPSG:3413 for `hirham5`).
- **`placement.py`**: loads a trained model from a W&B run, then runs DeepSensor's
  `GreedyAlgorithm` with a chosen acquisition function (`ContextDist`, `Stddev`,
  `MeanMarginalEntropy`, `OracleRMSE`, ...) to propose new sensor locations, saving results and a
  summary plot per acquisition function. Its search grid (without a `search_mask_file`) and
  target mask both come from `land_data_mask`: the land-sea mask coarsened by
  `search_resolution` / `pred_resolution` (0 = full resolution; land fraction > `min_land`),
  minus cells whose centre pixel has no target data. On HIRHAM5 ice-free land has no melt data,
  so a sensor there observes nothing and a target there has no truth. It runs the search as `utils/greedy.py`'s
  `ResumableGreedyAlgorithm`, which (with `placement.checkpoint`, on by default) saves every
  greedy iteration of a sequential acquisition function to `<acq_fn>/checkpoints/<name>/`
  (`placement_checkpoint_dir`: the run suffix without `n_new`) and, on a rerun, replays the
  saved iterations instead of searching them again — so an interrupted search resumes, and a
  larger `n_new` extends an earlier one. It only overrides `_single_greedy_iteration`, so
  infill values still come from the original tasks and a resumed search matches an
  uninterrupted one. A checkpoint from a different search (model run, dates, grid, masks, ...) raises
  rather than being reused.
- **`placement_eval.py`**: loads a trained model from a W&B run plus a `placement.py` output CSV
  (`newplace_file`), then adds the proposed placements one at a time to the existing stations as
  context, predicting over the full grid at each step and recording RMSE/MAE/mean std
  (`compute_grid_metrics`)/NLL, saving the predictions (NetCDF), metric curves (CSV) and a plot of
  them and, if `placement_eval.log_wandb`, logging the curves (against `n_added`, with the
  existing-network values under `baseline/`) to a linked W&B evaluation run, plus
  `placement.py`'s map for that run (`placement_map_file`) and the run's `acq_fn`/`seed`/
  `method_type`/`oracle`/`n_new`/`search_resolution`/`weights` (`placement_run_fields`,
  parsed from the `newplace_file` name) as config fields for grouping runs in W&B.
  `placement.py`'s output names are built (`placement_run_suffix`) and parsed
  (`placement_run_fields`, `placement_run_parameters`, `placement_map_file`) only in
  `utils/placement_files.py`, which the placement scripts share — change the format there.
- **`placement_compare.py`**: loads no model; reads every `placement_eval.py` metrics CSV for
  one training run and date sampling and plots RMSE/MAE/NLL against placement iteration, one
  line per acquisition function (styles in `METHOD_STYLES`, matching the demo's figure;
  multi-seed methods such as Random as a mean with a min–max band). The curves must share their
  run parameters (`n_new`, `search_resolution`, `weights`) unless filtered to one value or
  listed in `split_by` (see `placement_compare.yaml`). Saves the figure and curves to the
  metrics folder and, if `log_wandb`, logs them plus a `placement.py` map per method (and
  split value) to a linked W&B run (job type `placement_compare`).
- **`placement_pareto.py`**: loads no model (`hirham5zarr` only); takes one `placement.py`
  acquisition-function file (`acq_file`) and a cost (`distance2stations`, `distance2border`,
  `elevation` or `albedo`), finds the Pareto-optimal cells trading the two off (`paretoset`),
  and saves the objective maps, Pareto mask/rank and the optimal sites' lon/lat under
  `placement/pareto/`, plus a combined scatter + rank-map figure. If
  `placement_pareto.log_wandb`, it logs that figure, the sites table (`pareto_sites_table`)
  and `n_pareto`/`n_ranks` to a linked W&B run (job type `placement_pareto`, with `acq_fn`/
  `cost` as config fields). Its sites aren't in `placement_eval.py`'s `newplace_file` format.
- **`transfer.py`**: transfer learning — fetches a pretrained run from W&B (`transfer.run_ref`,
  via `fetch_run_files`; its own run is started with `init_wandb_run`),
  rebuilds its exact architecture by passing its saved `model_config.json` (every
  `construct_neural_process` argument, incl. `internal_density`) back to `ConvNP` (replacing the
  experiment's `model` section), normalises the selected experiment's dataset with the pretrained
  `DataProcessor`, checks the context/target structure (`check_task_loader_compatible`) and
  time offsets (`check_context_delta_t`) match, and logs/warns
  about how its variables pair by position with the pretrained run's `run_config.yaml`
  (`check_variable_order`; names may differ across sources, so only apparent reordering warns),
  sets what to train per `transfer.method` (`prepare_for_fine_tuning`: `full` = every parameter
  except optional name-prefix `freeze`s; `film` = freeze everything and train only FiLM layers
  added to the UNet, see `models/film.py`), logs a zero-shot baseline (and, via
  `Trainer.set_baseline`, saves the pretrained weights as the epoch-0 best checkpoint, so
  fine-tuning has to beat them), and fine-tunes with `Trainer`. It reuses `interpolation.py`'s `prepare_training_data` (dates → data → stations →
  task streams) rather than copying it, so fixes there apply to both.

These scripts all follow the same shape: parse config/CLI args → build the source-specific data
loader → sample dates (`"seasonal"`, a Gaussian-weighted-by-day-of-year subsample, or
`"regular"`, a fixed-stride `pd.date_range`; `inference.py` only supports the latter) → build
station locations (snapping to nearest grid cell via `find_xy_for_points`, filtered by land-sea
mask for `hirham5zarr` or by domain bounding box otherwise) → hand off to
model/training/placement logic. When editing one of these code paths, check whether the same fix
is needed in the other scripts.

`scripts/preprocessing/hirham5_create_basefile.py` is a standalone preprocessing script (not part
of the train/infer/place pipeline above) that builds the HIRHAM5 base NetCDF file.

### Demo site (`demo/`, `src/ds_greenland/demo/`)

`demo/` is a static presentation site (plain HTML + `nav.js`'s `<site-shell>` element). Its Data
page iframes `demo/dashboard/`, a Plotly dashboard that reads `./api/*` from the local server in
`src/ds_greenland/demo/` (`uv run python -m ds_greenland.demo`, Python 3.12+ — see the README): `source.py`
opens the Arraylake/Icechunk repo, `dashboard.py` discovers experiments/variables and builds
domain-mean series and on-demand cartopy maps (cached per snapshot), and `server.py` is the FastAPI
app serving `/dashboard/api/*` plus the static site at `/`. Its deps are the `demo` dependency
group; tests (`tests/demo/`) use an in-memory zarr group instead of Arraylake.

Run the demo (and anything else needing Arraylake) with `UV_PROJECT_ENVIRONMENT=.venv-demo uv run
--python 3.12 ...`, never a bare `uv run --python 3.12`: the main `.venv` is Python 3.11, and the
next plain `uv run` rebuilds it — pulling the environment out from under a running demo server
(its periodic Arraylake credential refresh then fails with `FileNotFoundError`).

Data the dashboard should hide is excluded server-side, in `dashboard.py`'s
`EXCLUDED_VARIABLES` (runoff `rogl`, albedo `albedom`) and `EXCLUDED_EXPERIMENTS`
(`baseline_10year`), which both the catalog and the series/map endpoints honour. Map colormaps
are also chosen server-side, in `dashboard.py`'s `MAP_CMAPS` (keyed on lowercased `long_name`;
surface melt uses the Results figure's reversed colorcet `linear_kryw_5_100_c67`, everything else
`DEFAULT_MAP_CMAP`, viridis). By default every date of a variable's map shares one colour scale:
the `MAP_PERCENTILES` (1st to 99th) over all dates and points, cached per snapshot; skewed
variables in `LOG_SCALE_VARIABLES` use a log scale instead. The sidebar's "Map colour scale"
choice (`scale` on `/map`, a `MapScale`) picks between that (`shared`), the data's min to max over
all dates (`full`), or the mapped date's own min to max, giving each date its own colour bar
(`date`; always linear, even for `LOG_SCALE_VARIABLES`). Display-side
choices live at the top of `demo/dashboard/app.js`: `DEFAULT_VARIABLE_NAMES` (shown on first load)
and `OUTPUT_VARIABLES` (long_name → display title for the sidebar's "Output variable" section;
everything else is an input variable). Variables are matched on `long_name`, not key. There's no
experiment picker — every experiment the server exposes is shown.

`snapshot.py` (`python -m ds_greenland.demo.snapshot`, run by hand before a demo, while online) saves an
offline copy of the API to `demo/dashboard/static-api/` (git-ignored): `repo.json`, `catalog.json`,
every series, map PNGs for `--map-variables` (default: every 2-D variable in the catalog) at `--map-freq` (default `MS`,
the 1st of each month), each in all three colour scales (`<date>.png`, `<date>-full.png` and
`<date>-date.png`; keep `snapshot.py`'s `MAP_SCALE_SUFFIXES` and `app.js`'s `SAVED_MAP_SUFFIXES` in sync), listed in
`maps/index.json`, and a copy of Plotly (keep `PLOTLY_URL` in sync
with the `<script>` in `dashboard/index.html`). If the live catalog fails or times out — or the
footer's "Use saved copy" button (shown only when a saved copy exists) is clicked — `app.js`
switches every request to that copy (noting its save date in the footer; there's deliberately no
banner), and snaps map dates to the nearest saved one.
The copy mirrors the catalog at save time, so it needs regenerating after the Arraylake data or the
server-side exclusions change — but not after front-end-only changes.

The Results tab's Pareto figure is generated by `demo/results/placement_pareto_demo.py`
(`uv run python demo/results/placement_pareto_demo.py`): it plots every complete result set under
`demo/results/pareto/` (discovered from `mask/<run>_<acq_fn>_<cost>.npy`, with matching `acq/`,
`cost/`, `rank/`, `placements/` files) to `demo/images/pareto/`, plus a `manifest.json` that
`demo/results.js` reads to show them (with a picker when there's more than one). The Overview page
loads the same script to show the first figure, without the picker.

### Plotting & metrics (`utils/plots.py`, `utils/metrics.py`)

`utils/plots.py` holds all matplotlib/cartopy figure-building code (prediction maps, PIT
histograms, new-placement maps in both lon/lat and native x/y grids). Its Greenland map
figures — `grid_metric_maps_plot` (per-cell RMSE/MAE/average std), `comparison_map_plot`
(true/predicted/residual/std) and `hexbin_parity_plot` — follow MeltEmulation's
`eval_model.py` (colour limits from the data's range unless fixed, black high-count hexbins)
and draw each panel with `plot_greenland_only`, which needs 2D geographic `lon`/`lat`
coordinates; `qq_plot` compares two distributions' quantiles (denser in the upper tail).
`utils/metrics.py` has `compute_pit_bernoulli_gamma`, the PIT calculation for
the zero-inflated Bernoulli-Gamma predictive distribution used to evaluate
precipitation-like targets (`compute_pit_zigamma_mixture` for the mixture version, and
`sample_zigamma_mixture` to draw from either), `compute_grid_metrics`/`compute_grid_metric_maps` (summary and
per-cell skill against the gridded truth), and `grid_cell_areas`/`total_mass_gt`/
`melt_extent_km2` (cell areas from 2D lon/lat, melt in Gt and melt extent in km², assuming
melt in mm w.e. per day).

### Configuration

Every script is a Hydra entry point composing its config from `src/ds_greenland/configs/`:
`base.yaml`/`inference.yaml`/`placement.yaml`/`placement_eval.yaml`/`placement_compare.yaml`/`transfer.yaml`
are the per-script entry configs (each defaulting to one `experiment`).
`configs/experiment/{carra2,hirham5}{,_debug}.yaml` each hold their own
`data`/`dataloader` section plus the `model`/`training`/`logging`/`visualization` values that
differ for that source; scalars identical across every source (optimizer/scheduler settings,
most of `logging`/`visualization`, ...) live once in `configs/experiment/common.yaml`, which
`carra2`/`hirham5` inherit from via `defaults: [common, _self_]`. `hirham5zarr.yaml` doesn't repeat
any of that — since it's identical to `hirham5.yaml` outside of the data backend, it inherits from
`hirham5.yaml` directly and overrides only `data`/`dataloader` fields (paths,
`context_var_IDs`/`context_delta_t` shape). `_debug` variants compose on top of their own prod counterpart the same way (`carra2_debug` on
`carra2`, `hirham5_debug` on `hirham5`, `hirham5zarr_debug` on `hirham5zarr`), overriding only the
fields that differ (paths, date ranges, epoch counts, ...). Because `hirham5zarr_debug` inherits
from `hirham5zarr` rather than from `hirham5_debug`, its debug-scale overrides (dates,
`model`/`training` sizing, W&B log frequency) are a near-verbatim copy of `hirham5_debug.yaml`'s
rather than inherited from it — keep the two in sync by hand if debug scale changes.
`inference.yaml`/`placement.yaml`/`placement_eval.yaml`/`transfer.yaml` additionally carry an
`inference:`/`placement:`/`placement_eval:`/`transfer:` section for that script's run-specific
parameters (`run_ref`, `acq_fn`, `n_new`, `newplace_file`, `freeze`, ...). Config sections map directly onto the pipeline stages above: `data` (source +
paths/dates), `dataloader` (sampling strategy/frequency), `model` (ConvNP architecture), `training`
(optimizer/scheduler/checkpointing), `logging` (W&B), `visualization`.

Production data paths aren't written out in full: every top-level config (including the two
preprocessing ones) selects `paths: jasmin` in its `defaults`, and `configs/paths/jasmin.yaml`
holds the shared JASMIN root as `paths.root`. The non-debug experiments and the preprocessing
configs build their paths from it (`"${paths.root}/..."`), so `paths.root=/elsewhere` moves them
all; `tests/test_configs.py` checks that no `/gws/` path bypasses it. The `_debug` experiments
keep their own local `data/...` paths. A new top-level config needs the same `paths: jasmin` line,
and a new data path should be written relative to `${paths.root}`.

Python logging for every entry point is configured by Hydra, not in the scripts: each top-level
config (`base`/`inference`/`placement`/`placement_eval`/`transfer`) selects `override hydra/job_logging:
ds_greenland` (`configs/hydra/job_logging/ds_greenland.yaml`), which logs to the console and to
`<hydra output dir>/<script>.log` at the level in `logging.log_level`. Scripts just call
`logging.getLogger(__name__)` — don't add `logging.basicConfig` (it's a no-op once Hydra has
configured the root logger) or `print` for progress messages. A new top-level config needs the same
`override hydra/job_logging: ds_greenland` line in its `defaults`.

To add a new experiment variant or a personal override without touching shared files, add a new
YAML under `configs/experiment/` that lists the base experiment in its own `defaults:` and overrides
only the changed keys (same pattern as the `_debug`/`hirham5zarr` files), or point `--config-name`
at an entirely separate top-level config (e.g. a gitignored `<name>.local.yaml` — see the README).

`configs/sweep/` holds [W&B Sweep](https://docs.wandb.ai/models/sweeps/) configs (not part of the
Hydra tree — consumed directly by the `wandb` CLI) for hyperparameter search over
`interpolation.py`; their `parameters:` keys are dotted Hydra config keys applied as CLI overrides
via the `${args_no_hyphens}` command macro — see `configs/sweep/example.yaml` and the README.

## Typing & docs conventions

- Type hints use PEP 604 unions (`X | None`, not `Optional[X]`/`Union`).
- Docstrings are NumPy-style (`Parameters`/`Returns`/`Raises`/`Attributes` sections).
- `mypy` config (`[tool.mypy]` in `pyproject.toml`) type-checks all of `src/ds_greenland` and `tests`;
  `deepsensor` is exempted from import-following (`follow_imports = "skip"`) since it ships no
  stubs, and `tests.*` is exempted from `disallow_untyped_defs`/`disallow_untyped_decorators` since
  pytest fixtures/decorators are commonly untyped.
