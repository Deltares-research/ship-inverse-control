# ship-inverse-control

Inverse modelling of ship controls from AIS data. For each ship trajectory it finds the rudder angle and engine thrust (`tau_X`) that, in a ship manoeuvring model (Clarke 1983), reproduce the observed track as closely as possible. The trajectory is divided into segments of 30 s, and the controls of each segment are found by optimization. The result is a data set of observations (state of the ship) with actions (rudder angle, thrust).

## Contents

- `src/ship_inverse_control/`
  - `ships.py`: the ship model and its simulation.
  - `trajectory.py`: the optimization of the controls per segment.
  - `pipeline.py`: runs the inversion and the evaluation day by day on a dask cluster.
  - `evaluation.py`: distance and optimization errors of the simulated trajectories, statistics and plots.
  - `currents.py`: water currents.
- `notebooks/`: `apply_inverse_modelling.ipynb` runs the pipeline, `evaluate_inverse_modelling.ipynb` analyses the evaluation, and `sensitivity-analysis.ipynb` compares results for different draughts.
- `tests/`, `scripts/`: tests (pytest) and a benchmark of the optimization.

## Usage

Install with [uv](https://docs.astral.sh/uv/) (`uv sync`), and run the tests with `uv run pytest`.

