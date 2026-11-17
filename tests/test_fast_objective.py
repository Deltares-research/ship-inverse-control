import numpy as np
import pytest

from synthetic import make_synthetic_trajectory

from ship_inverse_control.trajectory import (
    FastTrajectoryObjective,
    create_ship_from_trajectory,
    evaluate_trajectory_imitation,
    find_optimal_controls_for_trajectory,
)


def _segments(traj, action_timestep=30):
    start = traj.get_start_time()
    n_actions = int((traj.get_end_time() - start).total_seconds() // action_timestep)
    for i in range(n_actions):
        a = start + np.timedelta64(i * action_timestep, "s")
        b = start + np.timedelta64((i + 1) * action_timestep, "s")
        yield traj.get_segment_between(a, b)


@pytest.mark.parametrize("seed,speed_ms", [(0, 5.0), (1, 8.0), (2, 0.05)])
def test_fast_objective_matches_reference(seed, speed_ms):
    traj, _ = make_synthetic_trajectory(n_actions=4, seed=seed, speed_ms=speed_ms)
    rng = np.random.default_rng(42)

    for segment in _segments(traj):
        ship = create_ship_from_trajectory(segment)
        fast = FastTrajectoryObjective(ship, segment)
        for _ in range(5):
            rudder = rng.uniform(-0.5, 0.5)
            tau_X = rng.uniform(-1e5, 3e5)
            expected = evaluate_trajectory_imitation(
                true_trajectory=segment,
                ship=ship,
                rudder_angle=rudder,
                tau_X=tau_X,
            )
            assert fast(rudder, tau_X) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_fast_objective_does_not_modify_ship():
    traj, _ = make_synthetic_trajectory(n_actions=2)
    segment = next(_segments(traj))
    ship = create_ship_from_trajectory(segment)
    fast = FastTrajectoryObjective(ship, segment)

    first = fast(0.1, 1e5)
    fast(-0.2, 2e5)
    assert fast(0.1, 1e5) == first
    assert len(ship.logbook) == 1


def test_find_optimal_controls_for_trajectory():
    traj, _ = make_synthetic_trajectory(n_actions=3)
    solutions = find_optimal_controls_for_trajectory(traj, tqdm_disable=True)

    assert [s["iteration"] for s in solutions] == [0, 1, 2]

    # the first segment starts from a known initial guess, which must be improved on
    first = solutions[0]
    ship = create_ship_from_trajectory(first["traj_segment"])
    start_error = FastTrajectoryObjective(ship, first["traj_segment"])(0.0, 1e5)
    assert first["optimization_error"] <= start_error

    for solution in solutions:
        segment = solution["traj_segment"]
        imitation = solution["traj_imitation"].df

        # the logbook trajectory covers the whole segment and carries the controls
        assert imitation.index[0] == segment.df.index[0]
        assert imitation.index[-1] == segment.df.index[-1]
        assert (imitation["rudder_angle"] == solution["rudder_angle"]).all()
        assert (imitation["tau_X"] == solution["tau_X"]).all()
