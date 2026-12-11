import geopandas as gpd
import pandas as pd
import pytest
from concurrent.futures import ThreadPoolExecutor

from synthetic import make_synthetic_trajectory

from ship_inverse_control import pipeline


def _points(traj_id, start, **kwargs):
    """AIS-like points of a synthetic trajectory, starting at `start`."""
    traj, _ = make_synthetic_trajectory(n_actions=3, traj_id=traj_id, **kwargs)
    df = traj.df.copy()
    df.index = df.index - df.index[0] + pd.Timestamp(start)
    df = df.rename_axis("t").reset_index()
    df["name"] = "ship"
    df["longitude"] = 4.0
    df["latitude"] = 52.0
    return gpd.GeoDataFrame(df, geometry="geometry")


@pytest.fixture(scope="module")
def points_dir(tmp_path_factory):
    """Hive-partitioned points: A crosses midnight, B is fine, C will fail."""
    points = pd.concat(
        [
            _points("A_0_2026-09-01 23:59:00", "2026-09-01 23:59:00", seed=0),
            _points("B_0_2026-09-02 10:00:00", "2026-09-02 10:00:00", seed=1),
            _points("C_0_2026-09-02 11:00:00", "2026-09-02 11:00:00", seed=2),
        ],
        ignore_index=True,
    )
    directory = tmp_path_factory.mktemp("points")
    for day, part in points.groupby(points["t"].dt.day):
        path = directory / f"year=2026/month=9/day={day}"
        path.mkdir(parents=True)
        gpd.GeoDataFrame(part, geometry="geometry").to_parquet(path / "part.parquet")
    return directory


@pytest.fixture(scope="module")
def executor():
    with ThreadPoolExecutor(max_workers=2) as executor:
        yield executor


def test_available_days(points_dir):
    assert pipeline.available_days(points_dir) == [(2026, 9, 1), (2026, 9, 2)]


def test_run_days(points_dir, executor, tmp_path, monkeypatch):
    inverse_ais = pipeline.inverse_ais

    def fail_for_c(ship_gdf):
        if ship_gdf["traj_id"].iloc[0].startswith("C"):
            raise KeyError("boom")
        return inverse_ais(ship_gdf)

    monkeypatch.setattr(pipeline, "inverse_ais", fail_for_c)
    output_dir = tmp_path / "evaluation"
    obs_dir = tmp_path / "obs"
    days = pipeline.available_days(points_dir)

    summaries = pipeline.run_days(
        executor, points_dir, days, output_dir, obs_dir=obs_dir
    )
    by_day = {s["day"]: s for s in summaries}
    # A starts on the first day and is processed completely, also after midnight
    assert by_day["2026-09-01"]["n_trajectories"] == 1
    assert by_day["2026-09-01"]["n_processed"] == 1
    assert by_day["2026-09-02"]["n_trajectories"] == 2
    assert by_day["2026-09-02"]["n_processed"] == 1
    assert by_day["2026-09-02"]["n_failed"] == 1

    errors = pd.read_parquet(output_dir / "distance-errors")
    assert set(errors["traj_id"]) == {
        "A_0_2026-09-01 23:59:00",
        "B_0_2026-09-02 10:00:00",
    }
    traj_a = errors[errors["traj_id"].str.startswith("A")]
    assert traj_a["t"].max() > pd.Timestamp("2026-09-02")
    assert not errors.duplicated(["traj_id", "t"]).any()

    # the failing trajectory is reported, and does not stop the others
    failures = pd.read_parquet(output_dir / "failures")
    assert failures["traj_id"].tolist() == ["C_0_2026-09-02 11:00:00"]
    assert "KeyError" in failures["error"].iloc[0]

    segments = pd.read_parquet(output_dir / "segments")
    assert not segments["diverged"].any()
    assert len(gpd.read_parquet(output_dir / "simulated-points")) > 0
    original = gpd.read_parquet(output_dir / "original-points")
    assert set(original["traj_id"]) == set(errors["traj_id"])

    # the observations are partitioned by the day of the action timestamp
    obs = gpd.read_parquet(obs_dir)
    assert {"year", "month", "day"} <= set(obs.columns)
    assert (obs_dir / "year=2026" / "month=9" / "day=1").is_dir()
    assert (obs_dir / "year=2026" / "month=9" / "day=2").is_dir()

    # finished days are skipped, and a forced rerun replaces the files
    assert pipeline.run_days(executor, points_dir, days, output_dir, obs_dir=obs_dir) == []
    pipeline.run_days(
        executor, points_dir, days[:1], output_dir, obs_dir=obs_dir, force=True
    )
    assert len(pd.read_parquet(output_dir / "distance-errors")) == len(errors)
    assert len(gpd.read_parquet(obs_dir)) == len(obs)


def test_batch_failure_is_reported(points_dir, executor, tmp_path, monkeypatch):
    """A batch that raises as a whole (e.g. a killed worker) is reported."""

    def crash(batch, output_dir, name, obs_dir=None):
        raise RuntimeError("worker died")

    monkeypatch.setattr(pipeline, "process_batch", crash)
    summary = pipeline.run_day(executor, points_dir, (2026, 9, 1), tmp_path)
    assert summary["n_failed"] == 1
    failures = pd.read_parquet(tmp_path / "failures")
    assert "worker died" in failures["error"].iloc[0]
