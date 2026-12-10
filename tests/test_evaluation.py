import numpy as np
import pandas as pd
import pytest

from synthetic import make_synthetic_trajectory

from ship_inverse_control.evaluation import (
    compute_distance_errors,
    evaluate_solutions,
    extract_segment_table,
    select_trajectory,
    summarize,
    summarize_by_horizon,
    summarize_segments,
)
from ship_inverse_control.trajectory import find_optimal_controls_for_trajectory


@pytest.fixture(scope="module")
def solutions():
    traj, _ = make_synthetic_trajectory(n_actions=4, seed=0)
    return pd.DataFrame(
        find_optimal_controls_for_trajectory(traj, tqdm_disable=True)
    )


def test_segment_table_has_all_optimization_errors(solutions):
    table = extract_segment_table(solutions)
    assert len(table) == len(solutions)
    assert (table["traj_id"] == "synthetic").all()
    np.testing.assert_array_equal(
        table["optimization_error"], solutions["optimization_error"]
    )


def test_initial_points_are_excluded(solutions):
    errors = compute_distance_errors(solutions, deduplicate=False)
    # one evaluated point less than the observations for each segment
    n_observations = sum(len(seg.df) for seg in solutions["traj_segment"])
    assert len(errors) == n_observations - len(solutions)
    assert (errors["seconds_since_init"] > 0).all()
    assert (errors["distance_m"] > 0).all()


def test_deduplicate_keeps_each_observation_once(solutions):
    errors = compute_distance_errors(solutions)
    assert not errors.duplicated(["traj_id", "t"]).any()
    # never the very first point of the trajectory
    first = solutions["traj_full"].iloc[0].df.index[0]
    assert first not in set(errors["t"])


def test_distance_matches_simulated_points(solutions):
    errors = compute_distance_errors(solutions, deduplicate=False)
    row = solutions.iloc[1]
    seg_errors = errors[errors["iteration"] == row["iteration"]]
    observed = row["traj_segment"].df.iloc[-1]
    simulated = row["traj_imitation"].df.iloc[-1]
    expected = observed.geometry.distance(simulated.geometry)
    assert seg_errors["distance_m"].iloc[-1] == pytest.approx(expected, abs=1e-6)


def test_statistics_and_evaluate(solutions):
    result = evaluate_solutions(solutions)
    errors = result["errors"]
    stats = summarize(errors)
    assert stats.loc["distance_m", "count"] == len(errors)
    assert stats.loc["distance_m", "max"] == errors["distance_m"].max()
    assert summarize(errors, by="traj_id").shape[0] == 1
    assert summarize_by_horizon(errors)["count"].sum() == len(errors)
    summary = summarize_segments(result["segments"], errors)
    assert len(summary) == len(solutions)
    assert {"simulated", "original"} <= set(result)
    assert len(result["original"]) == len(solutions.iloc[0]["traj_full"].df)


def test_select_trajectory(solutions):
    assert len(select_trajectory(solutions, "synthetic")) == len(solutions)
    assert len(select_trajectory(solutions, "other")) == 0


def test_plots_and_parquet_roundtrip(solutions, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ship_inverse_control import evaluation

    result = evaluate_solutions(solutions)
    errors, segments = result["errors"], result["segments"]
    summary = summarize_segments(segments, errors)
    fig, axes = plt.subplots(2, 3)
    evaluation.plot_distance_distribution(errors, axes[0, 0])
    evaluation.plot_distance_by_horizon(errors, axes[0, 1])
    evaluation.plot_distance_over_time(errors, "synthetic", axes[0, 2])
    evaluation.plot_optimization_error(segments, axes[1, 0])
    evaluation.plot_optimization_error_vs_distance(summary, ax=axes[1, 1])
    plt.close(fig)

    result["simulated"].to_parquet(tmp_path / "simulated.parquet")
    result["original"].to_parquet(tmp_path / "original.parquet")


def test_dtypes_match_meta(solutions):
    from ship_inverse_control import evaluation

    for table, meta in [
        (compute_distance_errors(solutions), evaluation.ERROR_META),
        (compute_distance_errors(solutions.iloc[:0]), evaluation.ERROR_META),
        (extract_segment_table(solutions), evaluation.SEGMENT_META),
        (extract_segment_table(solutions.iloc[:0]), evaluation.SEGMENT_META),
    ]:
        assert list(table.columns) == list(meta.columns)
        assert table.dtypes.to_dict() == meta.dtypes.to_dict()


def test_write_geometry_partition(solutions, tmp_path):
    import geopandas as gpd

    from ship_inverse_control import evaluation

    summary = evaluation.write_geometry_partition(
        solutions, tmp_path, partition_info={"number": 3}
    )
    assert summary.dtypes.to_dict() == evaluation.WRITE_META.dtypes.to_dict()
    assert summary["n_trajectories"].iloc[0] == 1

    simulated = gpd.read_parquet(tmp_path / "simulated-points")
    original = gpd.read_parquet(tmp_path / "original-points")
    assert len(simulated) == summary["n_simulated_points"].iloc[0]
    assert len(original) == len(solutions.iloc[0]["traj_full"].df)

    empty = evaluation.write_geometry_partition(solutions.iloc[:0], tmp_path)
    assert empty.dtypes.to_dict() == evaluation.WRITE_META.dtypes.to_dict()
    assert empty["n_simulated_points"].iloc[0] == 0


@pytest.fixture
def diverged_solutions(solutions):
    """Solutions where the simulation of segment 1 lost its date and position."""
    import copy

    import shapely

    solutions = solutions.copy()
    imitation = copy.deepcopy(solutions.loc[1, "traj_imitation"])
    df = imitation.df.copy()
    index = df.index.to_series()
    index.iloc[-1] = pd.NaT
    df.index = pd.DatetimeIndex(index)
    df.iloc[-2, df.columns.get_loc("geometry")] = shapely.Point(np.nan, np.nan)
    imitation.df = df
    solutions["traj_imitation"] = solutions["traj_imitation"].astype(object)
    solutions.at[1, "traj_imitation"] = imitation
    return solutions


def test_diverged_segment_gives_nan_errors_and_flag(solutions, diverged_solutions):
    segments = extract_segment_table(diverged_solutions)
    assert segments["diverged"].tolist() == [False, True, False, False]

    errors = compute_distance_errors(diverged_solutions, deduplicate=False)
    reference = compute_distance_errors(solutions, deduplicate=False)
    assert len(errors) == len(reference)
    in_segment = errors["iteration"] == 1
    # the last AIS point of the segment has no valid simulated point (the
    # other broken point is a substep that is not compared with an AIS point)
    assert errors.loc[in_segment, "distance_m"].isna().sum() == 1
    assert errors.loc[~in_segment, "distance_m"].notna().all()

    summary = summarize_segments(segments, errors)
    assert np.isnan(summary.loc[1, "last_distance_m"])
    assert np.isfinite(summary.loc[1, "mean_distance_m"])


def test_empty_and_nan_statistics(diverged_solutions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ship_inverse_control import evaluation

    errors = compute_distance_errors(diverged_solutions.iloc[:0])
    assert summarize_by_horizon(errors).empty
    fig, axes = plt.subplots(1, 3)
    evaluation.plot_distance_distribution(errors, axes[0])
    evaluation.plot_distance_by_horizon(errors, axes[1])
    evaluation.plot_distance_over_time(errors, "synthetic", axes[2])
    plt.close(fig)

    errors = compute_distance_errors(diverged_solutions)
    assert summarize(errors).loc["distance_m", "count"] == errors["distance_m"].notna().sum()
