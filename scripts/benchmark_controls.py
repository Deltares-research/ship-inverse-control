"""Time the control optimization on a synthetic trajectory and print the results.

Usage: python scripts/benchmark_controls.py [n_actions] [output.json]
"""

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from synthetic import make_synthetic_trajectory  # noqa: E402

from ship_inverse_control.trajectory import find_optimal_controls_for_trajectory  # noqa: E402


def main():
    n_actions = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    logging.disable(logging.CRITICAL)

    traj, true_controls = make_synthetic_trajectory(n_actions=n_actions)
    print(f"{len(traj.df)} points, {n_actions} actions")

    start = time.perf_counter()
    solutions = find_optimal_controls_for_trajectory(traj, tqdm_disable=True)
    elapsed = time.perf_counter() - start

    rows = [
        {
            "rudder_angle": s["rudder_angle"],
            "tau_X": s["tau_X"],
            "error": s["optimization_error"],
        }
        for s in solutions
    ]
    for (rud, tau), row in zip(true_controls, rows):
        print(
            f"true rudder {rud:+.4f} tau {tau:9.0f} | "
            f"found rudder {row['rudder_angle']:+.4f} tau {row['tau_X']:9.0f} "
            f"error {row['error']:.3f}"
        )
    print(f"elapsed: {elapsed:.2f}s ({elapsed / max(len(rows), 1):.2f}s per segment)")

    if out_path:
        Path(out_path).write_text(json.dumps({"elapsed": elapsed, "rows": rows}))


if __name__ == "__main__":
    main()
