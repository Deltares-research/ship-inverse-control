"""Inverse modelling of AIS trajectories, one day at a time.

The inversion, the evaluation (see `ship_inverse_control.evaluation`) and the
writing of the results happen in a single task per batch of trajectories. Only
small summaries come back to the client, so the heavy trajectory objects never
leave the worker that created them, and no (fragile, memory hungry) shuffle of
the whole dataset is needed.

Output layout in `output_dir` (one file per batch, `part-<day>-<batch>.parquet`):

- `distance-errors`, `segments`, `simulated-points`, `original-points`:
  see `ship_inverse_control.evaluation`.
- `failures`: trajectories that could not be processed, with the traceback.
- `days`: a JSON file per finished day. Days with a file are skipped.

The observations with actions go to `obs_dir`, partitioned by
`year=/month=/day=` of the action timestamp, like before.
"""

import json
import logging
import pathlib
import re
import time
import traceback
from concurrent.futures import Executor, as_completed
from typing import Callable, Optional

import geopandas as gpd
import movingpandas as mpd
import pandas as pd
from tqdm.auto import tqdm

import ship_inverse_control.trajectory
from ship_inverse_control import evaluation

logger = logging.getLogger(__name__)

SOLUTION_COLUMNS = [
    "timestamp",
    "rudder_angle",
    "tau_X",
    "optimization_error",
    "traj_full",
    "traj_segment",
    "traj_imitation",
    "iteration",
]

EVALUATION_TABLES = {
    "distance-errors": "errors",
    "segments": "segments",
    "simulated-points": "simulated",
    "original-points": "original",
}
FAILURES = "failures"
DAYS = "days"


def inverse_ais(ship_gdf):
    """The optimal controls for the (single) trajectory in `ship_gdf`."""
    trajectories = mpd.TrajectoryCollection(
        ship_gdf, traj_id_col="traj_id", t="t", obj_id_col="name"
    )

    # movingpandas drops trajectories with fewer than two points
    if len(trajectories.trajectories) == 0:
        return pd.DataFrame(columns=SOLUTION_COLUMNS)

    trajectory = trajectories.trajectories[0]

    solutions = ship_inverse_control.trajectory.find_optimal_controls_for_trajectory(
        trajectory, tqdm_disable=True
    )
    if len(solutions) == 0:
        return pd.DataFrame(columns=SOLUTION_COLUMNS)
    return pd.DataFrame(solutions)


def create_obs_action(df):
    """The observation (initial state of a segment) with its last position."""
    traj_imitated = df["traj_imitation"]
    traj_full = df["traj_full"]
    traj_id = traj_full.df["traj_id"].iloc[0]

    first_obs = traj_imitated.df.iloc[0].copy()
    first_obs["traj_id"] = traj_id
    first_obs["timestamp"] = df["timestamp"]

    last_obs = traj_full.df.iloc[-1]
    first_obs["last_lon"] = last_obs["longitude"]
    first_obs["last_lat"] = last_obs["latitude"]

    first_obs["year"] = first_obs["timestamp"].year
    first_obs["month"] = first_obs["timestamp"].month
    first_obs["day"] = first_obs["timestamp"].day

    return first_obs.drop(["eta", "nu"])


def process_trajectory(ship_gdf: gpd.GeoDataFrame) -> Optional[dict]:
    """Inverse model one trajectory and evaluate it.

    Returns None if there is nothing to model, otherwise the tables
    `errors`, `segments`, `simulated`, `original` and `obs`.
    """
    ship_gdf = ship_gdf.copy()
    ship_gdf["heading"] = ship_gdf["heading"].fillna(ship_gdf["direction"])
    solutions = inverse_ais(ship_gdf)
    if len(solutions) == 0:
        return None

    obs = gpd.GeoDataFrame(
        solutions.apply(create_obs_action, axis=1), geometry="geometry"
    )
    return {**evaluation.evaluate_solutions(solutions), "obs": obs}


def _write(table: pd.DataFrame, directory, name: str):
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table.to_parquet(directory / name)


def process_batch(
    batch: gpd.GeoDataFrame,
    output_dir,
    batch_name: str,
    obs_dir=None,
) -> dict:
    """Process all trajectories (`traj_id`) in `batch` and write the results.

    A trajectory that raises is logged and reported in the returned summary;
    it does not stop the other trajectories.

    Returns:
        A dict with the number of processed trajectories and a list of
        failures (`traj_id` and `error`).
    """
    tables = {name: [] for name in [*EVALUATION_TABLES.values(), "obs"]}
    failures = []
    n_processed = 0
    for traj_id, ship_gdf in batch.groupby("traj_id", sort=True):
        try:
            result = process_trajectory(ship_gdf)
        except Exception:
            logger.exception("trajectory %s failed", traj_id)
            failures.append({"traj_id": traj_id, "error": traceback.format_exc()})
            continue
        if result is None:
            continue
        n_processed += 1
        for name, table in result.items():
            tables[name].append(table)

    file_name = f"part-{batch_name}.parquet"
    for directory, name in EVALUATION_TABLES.items():
        if tables[name]:
            table = pd.concat(tables[name], ignore_index=True)
            _write(table, pathlib.Path(output_dir) / directory, file_name)

    if obs_dir is not None and tables["obs"]:
        obs = pd.concat(tables["obs"], ignore_index=True)
        keys = ["year", "month", "day"]
        for (year, month, day), part in obs.groupby(keys):
            _write(
                gpd.GeoDataFrame(part.drop(columns=keys), geometry="geometry"),
                pathlib.Path(obs_dir) / f"year={year}" / f"month={month}" / f"day={day}",
                file_name,
            )

    return {"batch": batch_name, "n_processed": n_processed, "failures": failures}


def available_days(points_dir) -> list[tuple[int, int, int]]:
    """The (year, month, day) partitions in the hive-partitioned `points_dir`."""
    pattern = re.compile(r"year=(\d+)/month=(\d+)/day=(\d+)$")
    days = set()
    for path in pathlib.Path(points_dir).glob("year=*/month=*/day=*"):
        match = pattern.search(path.as_posix())
        if match:
            days.add(tuple(int(g) for g in match.groups()))
    return sorted(days)


def _start_day(points: gpd.GeoDataFrame) -> pd.Series:
    """The day on which each trajectory starts, as `YYYY-MM-DD`.

    This is the date in the `traj_id` (`<mmsi_hash>_<n>_<start time>`); if it
    is missing, the day of the first point that was loaded.
    """
    from_id = points["traj_id"].str.extract(r"_(\d{4}-\d{2}-\d{2})[ T]\d")[0]
    first_point = points.groupby("traj_id")["t"].transform("min").dt.strftime("%Y-%m-%d")
    return from_id.fillna(first_point)


def _load_points(points_dir, days) -> gpd.GeoDataFrame:
    import dask_geopandas as dgpd

    frames = []
    for year, month, day in days:
        ddf = dgpd.read_parquet(
            points_dir,
            filters=[("year", "==", year), ("month", "==", month), ("day", "==", day)],
        )
        frames.append(ddf.compute())
    return pd.concat(frames, ignore_index=True)


def _clear_day(directories, day_tag: str):
    for directory in directories:
        for path in pathlib.Path(directory).rglob(f"part-{day_tag}-*.parquet"):
            path.unlink()


def run_day(
    executor: Executor,
    points_dir,
    day: tuple[int, int, int],
    output_dir,
    obs_dir=None,
    select: Optional[Callable[[gpd.GeoDataFrame], gpd.GeoDataFrame]] = None,
    days_ahead: int = 1,
    batch_size: int = 10,
    force: bool = False,
) -> Optional[dict]:
    """Inverse model and evaluate all trajectories that start on `day`.

    The points of the following `days_ahead` days are loaded too, since a
    trajectory continues after midnight. A day is skipped if it was finished
    before, unless `force` is set (its earlier files are then replaced).

    Args:
        executor: Runs the batches, e.g. `client.get_executor(pure=False)` of a
            dask distributed client, or a `concurrent.futures` executor.
        points_dir: The AIS points, partitioned by `year`, `month` and `day`.
        day: (year, month, day).
        output_dir: Where the evaluation tables are written.
        obs_dir: Where the observations with actions are written (optional).
        select: Optional filter on the points, e.g. on the time of day.
        days_ahead: Number of days after `day` to load.
        batch_size: Number of trajectories per task. A batch that crashes its
            worker is reported as failed as a whole.

    Returns:
        A summary of the day, or None if it was skipped.
    """
    output_dir = pathlib.Path(output_dir)
    tag = "-".join(f"{part:02d}" for part in (day[0], day[1], day[2]))
    marker = output_dir / DAYS / f"{tag}.json"
    if marker.exists() and not force:
        return None

    directories = [output_dir / name for name in [*EVALUATION_TABLES, FAILURES]]
    if obs_dir is not None:
        directories.append(pathlib.Path(obs_dir))
    _clear_day(directories, tag)

    start = pd.Timestamp(year=day[0], month=day[1], day=day[2])
    wanted = [
        (d.year, d.month, d.day)
        for d in pd.date_range(start, periods=days_ahead + 1, freq="D")
    ]
    existing = set(available_days(points_dir))
    points = _load_points(points_dir, [d for d in wanted if d in existing])
    if select is not None:
        points = select(points)
    if len(points) > 0:
        points = points[_start_day(points) == start.strftime("%Y-%m-%d")]

    started = time.time()
    traj_ids = sorted(points["traj_id"].unique())
    batch_of = {traj_id: i // batch_size for i, traj_id in enumerate(traj_ids)}
    points = points.assign(_batch=points["traj_id"].map(batch_of))

    futures = {}
    for index, batch in points.groupby("_batch"):
        batch = batch.drop(columns="_batch")
        name = f"{tag}-{index:04d}"
        future = executor.submit(process_batch, batch, output_dir, name, obs_dir)
        futures[future] = (name, sorted(batch["traj_id"].unique()))

    n_processed = 0
    failures = []
    for future in tqdm(as_completed(futures), total=len(futures), desc=tag, leave=False):
        name, batch_traj_ids = futures[future]
        try:
            result = future.result()
        except Exception as error:
            # e.g. KilledWorker: the batch crashed its worker
            message = f"batch {name} failed: {error!r}"
            logger.error(message)
            failures += [{"traj_id": t, "error": message} for t in batch_traj_ids]
            continue
        n_processed += result["n_processed"]
        failures += result["failures"]

    if failures:
        table = pd.DataFrame(failures)
        _write(table, output_dir / FAILURES, f"part-{tag}-0000.parquet")

    summary = {
        "day": tag,
        "n_trajectories": len(traj_ids),
        "n_processed": n_processed,
        "n_failed": len(failures),
        "seconds": round(time.time() - started, 1),
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(summary))
    return summary


def run_days(executor, points_dir, days, output_dir, **kwargs) -> list[dict]:
    """`run_day` for all `days`; returns the summaries of the days that ran."""
    summaries = []
    for day in tqdm(days, desc="days"):
        summary = run_day(executor, points_dir, day, output_dir, **kwargs)
        if summary is not None:
            logger.info("day finished: %s", summary)
            summaries.append(summary)
    return summaries
