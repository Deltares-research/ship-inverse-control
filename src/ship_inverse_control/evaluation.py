"""Evaluation of the results of `find_optimal_controls_for_trajectory`.

The input of most functions is a "solutions" dataframe, with one row per
optimized segment and the columns `SOLUTION_COLUMNS` of
`apply_inverse_modelling.ipynb` (`traj_full`, `traj_segment` and
`traj_imitation` hold movingpandas trajectories). If it has no `traj_id`
column, the id is taken from `traj_full`.
"""

import pathlib

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEGMENT_COLUMNS = [
    "traj_id",
    "iteration",
    "timestamp",
    "rudder_angle",
    "tau_X",
    "optimization_error",
]

ERROR_COLUMNS = [
    "traj_id",
    "iteration",
    "segment_timestamp",
    "t",
    "seconds_since_init",
    "distance_m",
    "heading_error_deg",
    "speed_error_ms",
]

# The tables below always have these dtypes, whatever the input, so the
# metadata of dask can be written down without running anything.
_TIME = "datetime64[us]"
SEGMENT_DTYPES = {
    "traj_id": "str",
    "iteration": "int64",
    "timestamp": _TIME,
    "rudder_angle": "float64",
    "tau_X": "float64",
    "optimization_error": "float64",
    "diverged": "bool",
}
ERROR_DTYPES = {
    "traj_id": "str",
    "iteration": "int64",
    "segment_timestamp": _TIME,
    "t": _TIME,
    "seconds_since_init": "float64",
    "distance_m": "float64",
    "heading_error_deg": "float64",
    "speed_error_ms": "float64",
}
WRITE_DTYPES = {
    "partition": "int64",
    "n_trajectories": "int64",
    "n_simulated_points": "int64",
    "n_original_points": "int64",
}


def _empty(dtypes: dict) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in dtypes.items()})


SEGMENT_META = _empty(SEGMENT_DTYPES)
ERROR_META = _empty(ERROR_DTYPES)
WRITE_META = _empty(WRITE_DTYPES)

# Columns of the simulated logbook that are arrays, and do not fit in parquet.
_ARRAY_COLUMNS = ["eta", "nu"]

PERCENTILES = [0.5, 0.9, 0.95, 0.99]
STATISTIC_COLUMNS = (
    ["count", "mean", "std", "rmse", "min"]
    + [f"p{round(q * 100)}" for q in PERCENTILES]
    + ["max"]
)


def _with_dtypes(df: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    df = df.copy()
    for column, dtype in dtypes.items():
        if dtype == _TIME:
            values = pd.to_datetime(df[column])
            if values.dt.tz is not None:
                values = values.dt.tz_convert("UTC").dt.tz_localize(None)
            df[column] = values
        df[column] = df[column].astype(dtype)
    return df[list(dtypes)]


def _traj_id(row) -> str:
    traj_id = row.get("traj_id")
    if traj_id is None or pd.isna(traj_id):
        traj_id = row["traj_full"].df["traj_id"].iloc[0]
    return traj_id


def select_trajectory(solutions: pd.DataFrame, traj_id: str) -> pd.DataFrame:
    """The rows of `solutions` that belong to the trajectory `traj_id`."""
    mask = [_traj_id(row) == traj_id for _, row in solutions.iterrows()]
    return solutions[mask]


def _valid_points(simulated: pd.DataFrame) -> pd.DataFrame:
    """The simulated points with a time and finite coordinates.

    The ship gets no date (NaT) when the simulation diverges, and its
    coordinates can then be NaN or infinite.
    """
    simulated = simulated.set_axis(pd.DatetimeIndex(simulated.index))
    x = simulated.geometry.x.to_numpy()
    y = simulated.geometry.y.to_numpy()
    return simulated[simulated.index.notna() & np.isfinite(x) & np.isfinite(y)]


def _is_diverged(row) -> bool:
    simulated = row["traj_imitation"].df
    return bool(
        len(_valid_points(simulated)) < len(simulated)
        or not np.isfinite(row["optimization_error"])
    )


def extract_segment_table(solutions: pd.DataFrame) -> pd.DataFrame:
    """Optimization error and controls of every optimized segment.

    Column `diverged` is True if the simulation of the segment has points
    without a time or with non-finite coordinates, or if the optimization error
    is not finite. The result has the dtypes and columns of `SEGMENT_META`.
    """
    if len(solutions) == 0:
        return SEGMENT_META.copy()
    table = pd.DataFrame(
        {
            "traj_id": [_traj_id(row) for _, row in solutions.iterrows()],
            **{c: solutions[c].values for c in SEGMENT_COLUMNS[1:]},
            "diverged": [_is_diverged(row) for _, row in solutions.iterrows()],
        }
    )
    return _with_dtypes(table.reset_index(drop=True), SEGMENT_DTYPES)


def extract_simulated_points(solutions: pd.DataFrame) -> gpd.GeoDataFrame:
    """All simulated points (every substep) of all segments.

    The first row of each segment is the initial state of the ship in that
    segment. Time is stored in column `t`, the segment in `iteration`.
    """
    frames = []
    for _, row in solutions.iterrows():
        df = row["traj_imitation"].df.drop(columns=_ARRAY_COLUMNS, errors="ignore")
        df = df.copy()
        df["traj_id"] = _traj_id(row)
        df["iteration"] = row["iteration"]
        df["segment_timestamp"] = row["timestamp"]
        frames.append(df.rename_axis("t").reset_index())
    if not frames:
        return gpd.GeoDataFrame(columns=["traj_id", "iteration", "t", "geometry"])
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry")


def extract_original_points(solutions: pd.DataFrame) -> gpd.GeoDataFrame:
    """The original AIS points, once per trajectory."""
    frames = []
    seen = set()
    for _, row in solutions.iterrows():
        traj_id = _traj_id(row)
        if traj_id in seen:
            continue
        seen.add(traj_id)
        df = row["traj_full"].df.copy()
        df["traj_id"] = traj_id
        frames.append(df.rename_axis("t").reset_index())
    if not frames:
        return gpd.GeoDataFrame(columns=["traj_id", "t", "geometry"])
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry")


def _segment_errors(
    observed: pd.DataFrame,
    simulated: pd.DataFrame,
    tolerance: pd.Timedelta,
) -> pd.DataFrame:
    """Errors of the simulated points at the observation times of one segment.

    AIS points without a valid simulated point (the simulation diverged) get
    NaN errors.
    """
    # The first observation is where the ship is initialized: error is 0.
    init_time = observed.index[0] if len(observed) else None
    observed = observed.iloc[1:]
    if observed.empty:
        return pd.DataFrame(columns=ERROR_COLUMNS[3:])

    simulated = _valid_points(simulated)
    simulated = simulated[~simulated.index.duplicated(keep="last")].sort_index()
    position = np.full(len(observed), -1)
    if len(simulated) > 0:
        position = simulated.index.get_indexer(
            observed.index, method="nearest", tolerance=tolerance
        )
    found = position >= 0
    matched = simulated.iloc[position[found]]

    def simulated_values(values) -> np.ndarray:
        result = np.full(len(observed), np.nan)
        result[found] = values
        return result

    def column(df, name):
        return df[name].to_numpy(dtype=float) if name in df else np.nan

    dx = observed.geometry.x.to_numpy() - simulated_values(matched.geometry.x.to_numpy())
    dy = observed.geometry.y.to_numpy() - simulated_values(matched.geometry.y.to_numpy())
    simulated_heading = simulated_values(column(matched, "heading"))
    simulated_speed = simulated_values(column(matched, "speed"))

    return pd.DataFrame(
        {
            "t": observed.index,
            "seconds_since_init": (observed.index - init_time).total_seconds(),
            "distance_m": np.hypot(dx, dy),
            # wrapped to [-180, 180)
            "heading_error_deg": (
                simulated_heading - column(observed, "heading") + 180
            )
            % 360
            - 180,
            "speed_error_ms": simulated_speed - column(observed, "speed"),
        }
    )


def compute_distance_errors(
    solutions: pd.DataFrame,
    tolerance: pd.Timedelta = pd.Timedelta(milliseconds=1),
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Distance between the original AIS points and the simulated trajectory.

    For each segment the simulated point at every AIS timestamp is compared
    to the AIS point, except for the first one (initialization, the distance
    is always 0). Since segments overlap by the time tolerance of the
    optimization, that AIS point is normally also the last point of the
    previous segment, where it is evaluated.

    Args:
        solutions: One row per optimized segment.
        tolerance: Maximum time difference between an AIS timestamp and the
            simulated point that is compared with it.
        deduplicate: An AIS point within the time tolerance of a segment
            boundary can be in two segments, and not be the initial point of
            either. Keep only the evaluation in the segment where it is
            furthest from the initialization.

    Returns:
        A dataframe with `ERROR_COLUMNS`: one row per (segment, AIS point),
        with the distance in metres (the CRS is a projected one),
        the heading error in degrees and the speed error in m/s
        (simulated - observed). AIS points of a segment where the simulation
        diverged (see `extract_segment_table`) have NaN errors.
    """
    frames = []
    for _, row in solutions.iterrows():
        errors = _segment_errors(
            row["traj_segment"].df, row["traj_imitation"].df, tolerance
        )
        if errors.empty:
            continue
        errors.insert(0, "segment_timestamp", row["timestamp"])
        errors.insert(0, "iteration", row["iteration"])
        errors.insert(0, "traj_id", _traj_id(row))
        frames.append(errors)

    if not frames:
        return ERROR_META.copy()

    errors = pd.concat(frames, ignore_index=True)
    if deduplicate:
        # prefer an evaluation with a valid simulated point
        errors = (
            errors.assign(_valid=errors["distance_m"].notna())
            .sort_values(["_valid", "seconds_since_init"], ascending=False)
            .drop_duplicates(["traj_id", "t"], keep="first")
            .sort_values(["traj_id", "t"])
            .reset_index(drop=True)
        )
    return _with_dtypes(errors, ERROR_DTYPES)


def write_geometry_partition(
    solutions: pd.DataFrame, output_dir, partition_info=None
) -> pd.DataFrame:
    """Write the simulated and original points of `solutions` to GeoParquet.

    Meant for `map_partitions` of dask (with `meta=WRITE_META`): the
    geometries are written by the workers, one file per partition, in the
    subdirectories `simulated-points` and `original-points` of `output_dir`.
    The columns of those tables depend on the AIS data, so they are not
    returned, which would require writing down their metadata. Every
    trajectory must be in a single partition. Returns a summary of what was
    written, with the dtypes of `WRITE_META`.
    """
    number = partition_info["number"] if partition_info else 0
    summary = {
        "partition": number,
        "n_trajectories": 0,
        "n_simulated_points": 0,
        "n_original_points": 0,
    }
    if len(solutions) > 0:
        simulated = extract_simulated_points(solutions)
        original = extract_original_points(solutions)
        for name, points in [
            ("simulated-points", simulated),
            ("original-points", original),
        ]:
            path = pathlib.Path(output_dir) / name
            path.mkdir(parents=True, exist_ok=True)
            points.to_parquet(path / f"part-{number:05d}.parquet")
        summary.update(
            n_trajectories=original["traj_id"].nunique(),
            n_simulated_points=len(simulated),
            n_original_points=len(original),
        )
    return _with_dtypes(pd.DataFrame([summary]), WRITE_DTYPES)


def evaluate_solutions(solutions: pd.DataFrame, **kwargs) -> dict:
    """Everything needed to evaluate the solutions of one or more trajectories."""
    return {
        "segments": extract_segment_table(solutions),
        "errors": compute_distance_errors(solutions, **kwargs),
        "simulated": extract_simulated_points(solutions),
        "original": extract_original_points(solutions),
    }


def summarize(
    df: pd.DataFrame, column: str = "distance_m", by=None
) -> pd.DataFrame:
    """Descriptive statistics of `column`, overall or grouped by `by`."""

    def stats(values: pd.Series) -> pd.Series:
        values = values.dropna()
        result = {
            "count": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "rmse": np.sqrt(np.mean(values**2)),
            "min": values.min(),
        }
        for q in PERCENTILES:
            result[f"p{round(q * 100)}"] = values.quantile(q)
        result["max"] = values.max()
        return pd.Series(result)

    if by is None:
        return stats(df[column]).to_frame(column).T
    grouped = df.groupby(by, observed=True)[column]
    return grouped.apply(stats).unstack()


def summarize_by_horizon(
    errors: pd.DataFrame, column: str = "distance_m", bin_width: float = 5.0
) -> pd.DataFrame:
    """Statistics per bin of time since the initialization of the segment."""
    horizon = errors["seconds_since_init"]
    if not horizon.notna().any():
        return pd.DataFrame(columns=STATISTIC_COLUMNS, index=pd.Index([], name="horizon"))
    edges = np.arange(0, np.ceil(horizon.max() / bin_width) * bin_width + bin_width, bin_width)
    binned = errors.assign(horizon=pd.cut(horizon, edges, include_lowest=True))
    return summarize(binned, column=column, by="horizon")


def summarize_segments(
    segments: pd.DataFrame, errors: pd.DataFrame
) -> pd.DataFrame:
    """Per segment: optimization error with mean, max and last distance.

    The mean and max skip NaN distances (diverged simulations); the last
    distance is that of the last AIS point, so NaN if it has no valid simulated point.
    """
    per_segment = errors.sort_values("t").groupby(["traj_id", "iteration"]).agg(
        n_points=("distance_m", "size"),
        mean_distance_m=("distance_m", "mean"),
        max_distance_m=("distance_m", "max"),
        last_distance_m=("distance_m", lambda distance: distance.iloc[-1]),
    )
    return segments.merge(per_segment, on=["traj_id", "iteration"], how="left")


def plot_distance_distribution(errors: pd.DataFrame, ax=None, bins=50):
    """Histogram of the distance errors with their empirical CDF."""
    if ax is None:
        _, ax = plt.subplots()
    distance = errors["distance_m"].dropna().sort_values()
    ax.hist(distance, bins=bins, color="tab:blue", alpha=0.7)
    ax.set_xlabel("distance to AIS point [m]")
    ax.set_ylabel("count")
    ecdf_ax = ax.twinx()
    ecdf_ax.plot(distance, np.arange(1, len(distance) + 1) / len(distance), color="k")
    ecdf_ax.set_ylabel("cumulative fraction")
    ecdf_ax.set_ylim(0, 1)
    return ax


def plot_distance_by_horizon(errors: pd.DataFrame, ax=None, bin_width=5.0):
    """Distance error against the time since the segment was initialized."""
    if ax is None:
        _, ax = plt.subplots()
    stats = summarize_by_horizon(errors, bin_width=bin_width)
    centers = [interval.mid for interval in stats.index]
    ax.scatter(
        errors["seconds_since_init"], errors["distance_m"], s=2, alpha=0.2, color="gray"
    )
    ax.plot(centers, stats["p50"], label="median")
    ax.plot(centers, stats["mean"], label="mean")
    ax.plot(centers, stats["p95"], label="95th percentile", linestyle="--")
    ax.set_xlabel("time since initialization [s]")
    ax.set_ylabel("distance to AIS point [m]")
    ax.legend()
    return ax


def plot_distance_over_time(errors: pd.DataFrame, traj_id: str, ax=None):
    """Distance error of one trajectory over time."""
    if ax is None:
        _, ax = plt.subplots()
    traj_errors = errors[errors["traj_id"] == traj_id]
    ax.plot(traj_errors["t"], traj_errors["distance_m"], marker=".")
    ax.set_xlabel("time")
    ax.set_ylabel("distance to AIS point [m]")
    ax.set_title(traj_id)
    return ax


def plot_optimization_error(segments: pd.DataFrame, ax=None, bins=50):
    """Histogram of the optimization error of all optimized segments."""
    if ax is None:
        _, ax = plt.subplots()
    ax.hist(segments["optimization_error"].dropna(), bins=bins, color="tab:orange")
    ax.set_xlabel("optimization error")
    ax.set_ylabel("count")
    return ax


def plot_optimization_error_vs_distance(
    segment_summary: pd.DataFrame, distance_column="mean_distance_m", ax=None
):
    """Optimization error against the distance error of the same segment."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(
        segment_summary["optimization_error"],
        segment_summary[distance_column],
        s=4,
        alpha=0.4,
    )
    ax.set_xlabel("optimization error")
    ax.set_ylabel(distance_column)
    return ax
