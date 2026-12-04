# Advanced SLAM Back-Ends — Rao-Blackwellized Particle Filtering

This lab estimates the position of a point robot and a map of five labeled, static landmarks. The robot starts at a known origin. A bootstrap particle filter samples robot paths and carries one conditional filter per landmark in each particle. The Cartesian model uses a Kalman filter and the range–bearing model uses an extended Kalman filter.

## Installation

Use Python 3.12. Copy `dataSimulationA.py` and `ellipse.py` from the UPSSITECH lab materials into the project directory. These original teaching files are credited to P. Danès and the University of Toulouse. The experiment runner uses both files, and the tests use the simulator. Run the commands below from the project directory.

**Windows PowerShell**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Usage

Run one paired simulation, then reproduce the report's 12-seed suite and run the tests.

```powershell
.\.venv\Scripts\python.exe experiments.py --output run_output/demo
.\.venv\Scripts\python.exe experiments.py --suite --output run_output/suite
.\.venv\Scripts\python.exe -m unittest -v
```

On Linux, use `.venv/bin/python` with the same arguments. For a single model or a custom configuration, use `--model cartesian` or `--model polar` with optional `--particles`, `--threshold` and `--seeds` arguments. For example, `experiments.py --model polar --particles 2000 --threshold 0.1 --seeds 4 5` runs two polar trials.

## Experimental results

At 1,000 particles and threshold 0.50, the mean robot RMSE was **0.380** in Cartesian, **0.377** in polar and **1.330** for prediction only. Final map RMSE was **0.284** and **0.287**, respectively. Errors are in simulation units and are averaged over 12 paired trials. Disabling resampling reduced mean effective sample size to about 5% of the particle count in both filters and raised mean robot RMSE above 0.70. The two sensors have different noise models. See the [report](SLAM_Report.pdf) for the comparison and its assumptions.

![Robot trajectories and final map estimates for simulator seed 0](results/geometry.png)

## Files

| Path | Contents |
| --- | --- |
| `rbpf.py` | Shared particle filter, Cartesian KF and polar EKF |
| `dataSimulationA.py`, `ellipse.py` | Local copies of the lab simulator and ellipse helper |
| `experiments.py`, `test_rbpf.py` | Experiment runner and nine unit tests |
| [results/](results/) | Per-run and aggregate CSV metrics, time series, seed-0 NPZ histories, environment information and figures |
| [SLAM_Report.pdf](SLAM_Report.pdf), [SLAM_Report.docx](SLAM_Report.docx) | Report and editable Word version |

Blank metric fields in the CSV indicate unavailable quantities. The example archives use time on the first axis for filtered histories and keep the simulator's `(2M, N)` observation layout. Map blocks are ordered by landmark label and then by coordinate. Undefined blocks are stored as NaNs.

## References

The UPSSITECH laboratory handout and P. Danès's SLAM course notes define the scenario and algorithm. The report lists the full references, including the original FastSLAM paper.
