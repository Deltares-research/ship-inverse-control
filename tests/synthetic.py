"""Synthetic AIS-like trajectories with known controls, used by tests and benchmarks."""

import datetime

import movingpandas as mpd
import numpy as np
import pandas as pd

from ship_inverse_control.ships import Ship
from ship_inverse_control.trajectory import simulate_ship_maneuver

START_TIME = pd.Timestamp("2026-09-01 18:00:00")


def make_synthetic_trajectory(
    n_actions: int = 6,
    action_timestep: int = 30,
    ais_interval: tuple[float, float] = (3.0, 8.0),
    speed_ms: float = 5.0,
    length: float = 100.0,
    seed: int = 0,
    traj_id: str = "synthetic",
):
    """Simulate a ship with piecewise-constant controls and sample it like AIS.

    Returns the trajectory and the list of true (rudder_angle, tau_X) per action.
    """
    rng = np.random.default_rng(seed)

    # irregular AIS-like reporting, with a point on every action boundary
    offsets = [0.0]
    for _ in range(n_actions):
        t = offsets[-1]
        end = t + action_timestep
        while True:
            # AIS timestamps have (at most) microsecond resolution
            t += round(rng.uniform(*ais_interval), 3)
            if t >= end - 1.0:
                break
            offsets.append(t)
        offsets.append(end)
    index = START_TIME + pd.to_timedelta(offsets, unit="s")

    ship = Ship(
        starting_point=None,
        speed_over_ground=speed_ms,
        course_over_ground=np.deg2rad(40),
        heading=np.deg2rad(40),
        L=length,
        start_time=START_TIME,
        id=traj_id,
        initial_tau_X=1e5,
    )
    true_controls = []
    for k in range(n_actions):
        rudder = float(rng.uniform(-0.25, 0.25))
        tau_X = float(rng.uniform(0.5e5, 2.5e5))
        true_controls.append((rudder, tau_X))
        in_segment = index[
            (index >= START_TIME + datetime.timedelta(seconds=k * action_timestep))
            & (
                index
                <= START_TIME + datetime.timedelta(seconds=(k + 1) * action_timestep)
            )
        ]
        simulate_ship_maneuver(
            ship,
            rudder_angle=rudder,
            tau_X=tau_X,
            timesteps=in_segment,
            make_copy=False,
        )

    # keep only the logbook rows that fall on the AIS sample times
    full = ship.trajectory.df
    full = full[~full.index.duplicated(keep="first")]
    full = full.reindex(index, method="nearest", tolerance=pd.Timedelta("1ms"))
    full = full.dropna(subset=["x"])

    df = full[["geometry"]].copy()
    df["heading"] = np.mod(np.rad2deg(full["psi"]), 360)
    df["cog"] = np.mod(full["cog"], 360)
    df["ship_length"] = length
    df["traj_id"] = traj_id

    traj = mpd.Trajectory(df, traj_id=traj_id)
    traj.add_speed(overwrite=True)
    traj.add_direction(overwrite=True)
    traj.df["sog"] = traj.df["speed"] * 1.943844
    return traj, true_controls
