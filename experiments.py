"""Run paired simulator trials and save numerical results and figures."""

import argparse
import csv
from pathlib import Path
import platform
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from dataSimulationA import dataSimulationA
from ellipse import ellipse
from rbpf import run_filter


MODELS = {"cartesian": "#176888", "polar": "#a64b34"}
DEFAULT_COUNT = 1000
DEFAULT_THRESHOLD = 0.5
COUNTS = (10, 100, 1000, 2000, 10000)
THRESHOLDS = (0.0, 0.01, 0.05, 0.10, 0.25, 0.5, 0.75)
METRICS = (
    "robot_rmse", "map_rmse", "mapped_landmarks", "resampling_count",
    "mean_ess_fraction", "singular_predictions", "seconds",
)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prior_mean(steps, transition, offset):
    mean = np.zeros((steps, 2))
    for step in range(1, steps):
        mean[step] = transition @ mean[step - 1] + offset.ravel()
    return mean


def rmse(estimate, truth):
    return float(np.sqrt(np.mean(np.sum((estimate - truth)**2, axis=-1))))


def representative_figures(output, examples, threshold):
    fig, axes = plt.subplots(1, len(examples), figsize=(8.0, 3.9), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for ax, (model, example) in zip(axes[0], examples.items()):
        time, robot, landmarks, baseline, result = example
        color = MODELS[model]
        ax.plot(*robot.T, color="0.25", lw=1.1, label="True path")
        ax.plot(*result.robot_mean.T, "--", color=color, lw=1.2, label="Estimated path")
        ax.scatter(*landmarks.T, marker="+", color="0.15", s=28, label="True landmarks")
        for index in np.flatnonzero(result.initialized[-1]):
            block = slice(2 * index, 2 * index + 2)
            center = result.map_mean[-1, index]
            ellipse(center, result.map_covariance[-1, block, block], color, ax=ax)
        ax.scatter(*result.map_mean[-1].T, marker="o", facecolors="none",
                   edgecolors=color, s=23, label="Estimated landmarks")
        for step in (10, 25, 40):
            ellipse(result.robot_mean[step], result.robot_covariance[step], color, ax=ax)
        ax.set(title=model.capitalize(), xlabel="x (simulation units)", aspect="equal")
    axes[0, 0].set_ylabel("y (simulation units)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, fontsize=8, loc="upper right")
    fig.suptitle("Robot trajectories and final landmark estimates")
    fig.savefig(output / "geometry.png", dpi=250)
    plt.close(fig)

    fig, (error_ax, ess_ax) = plt.subplots(2, 1, figsize=(7.8, 4.3),
                                           sharex=True, layout="constrained")
    error_ax.plot(time, np.linalg.norm(baseline - robot, axis=1), color="0.35",
                  linestyle=":", label="Prediction only")
    for model, (time, robot, _, _, result) in examples.items():
        color = MODELS[model]
        error_ax.plot(time, np.linalg.norm(result.robot_mean - robot, axis=1),
                      color=color, label=model.capitalize())
        fraction = result.ess / result.weights.shape[1]
        ess_ax.plot(time, fraction, color=color, label=model.capitalize())
        mask = result.resampled
        ess_ax.scatter(time[mask], fraction[mask], color=color, s=13)
    ess_ax.axhline(threshold, color="0.35", linestyle=":", label="Threshold")
    error_ax.set(ylabel="Position error\n(simulation units)", title="Localization error and particle degeneracy")
    ess_ax.set(xlabel="Time step", ylabel="ESS / particle count", ylim=(0, 1.06))
    for ax in (error_ax, ess_ax):
        ax.legend(ncols=3, fontsize=8, loc="upper right")
    fig.savefig(output / "diagnostics.png", dpi=250)
    plt.close(fig)


def scaling_figure(output, summaries, models):
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.25), layout="constrained")
    for model in models:
        rows = sorted(
            (row for row in summaries if row["model"] == model
             and row["threshold"] == DEFAULT_THRESHOLD),
            key=lambda row: row["particles"],
        )
        for ax, metric in zip(axes, ("robot_rmse", "map_rmse", "seconds")):
            ax.errorbar([row["particles"] for row in rows],
                        [row[f"{metric}_mean"] for row in rows],
                        yerr=[row[f"{metric}_sd"] for row in rows],
                        color=MODELS[model], marker="o", markersize=4, capsize=3,
                        label=model.capitalize())
    for ax, title, label in zip(
        axes, ("Localization", "Mapping", "Runtime"),
        ("Robot RMSE (simulation units)", "Final map RMSE (simulation units)", "Filter time (s)"),
    ):
        ax.set(title=title, xlabel="Particle count", ylabel=label, xscale="log")
        ax.set_xticks(COUNTS, ["10", "100", "1k", "2k", "10k"])
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.savefig(output / "scaling.png", dpi=250)
    plt.close(fig)


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["model"], row["particles"], row["threshold"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for (model, count, threshold), trials in groups.items():
        summary = dict(model=model, particles=count, threshold=threshold, trials=len(trials))
        for name in METRICS:
            values = [trial[name] for trial in trials if trial[name] is not None]
            summary[f"{name}_mean"] = np.mean(values) if values else None
            summary[f"{name}_sd"] = np.std(values, ddof=1) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def run_experiments(output, seeds, models, suite, particles, threshold):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.22,
                         "axes.spines.top": False, "axes.spines.right": False})
    configurations = [(particles, threshold)]
    if suite:
        configurations = [(count, DEFAULT_THRESHOLD) for count in COUNTS]
        configurations += [(DEFAULT_COUNT, value) for value in THRESHOLDS
                           if value != DEFAULT_THRESHOLD]
    rows, histories, examples = [], [], {}
    for seed in seeds:
        for index, model in enumerate(models):
            np.random.seed(seed)
            (steps, time, _, observations, transition, offset, _, _, process_noise,
             measurement_noise, truth) = dataSimulationA(int(model == "polar"))
            time = time.ravel()
            robot, landmarks = truth[:2].T, truth[2:, -1].reshape(-1, 2)
            if index == 0:
                start = perf_counter()
                baseline = prior_mean(steps, transition, offset)
                elapsed = perf_counter() - start
                rows.append(dict(model="prediction", particles=0, threshold=None, seed=seed,
                                 filter_seed=None, robot_rmse=rmse(baseline, robot),
                                 map_rmse=None, mapped_landmarks=0, resampling_count=None,
                                 mean_ess_fraction=None, singular_predictions=None,
                                 seconds=elapsed))
            for count, fraction in configurations:
                filter_seed = 10_000 + seed
                start = perf_counter()
                result = run_filter(observations, transition, offset, process_noise,
                                    measurement_noise, model, count, fraction, filter_seed)
                elapsed = perf_counter() - start
                mapped = result.initialized[-1]
                map_rmse = rmse(result.map_mean[-1, mapped], landmarks[mapped]) if mapped.any() else None
                rows.append(dict(model=model, particles=count, threshold=fraction, seed=seed,
                                 filter_seed=filter_seed, robot_rmse=rmse(result.robot_mean, robot),
                                 map_rmse=map_rmse, mapped_landmarks=int(mapped.sum()),
                                 resampling_count=int(result.resampled.sum()),
                                 mean_ess_fraction=float(np.mean(result.ess / count)),
                                 singular_predictions=int(result.singular_predictions.sum()),
                                 seconds=elapsed))
                for step in range(steps):
                    histories.append(dict(model=model, particles=count, threshold=fraction,
                                          seed=seed, step=step, ess=result.ess[step],
                                          ess_fraction=result.ess[step] / count,
                                          resampled=int(result.resampled[step]),
                                          robot_error=np.linalg.norm(result.robot_mean[step] - robot[step])))
                if seed == seeds[0] and (count, fraction) == (particles, threshold):
                    examples[model] = (time, robot, landmarks, baseline, result)
                    np.savez_compressed(
                        output / f"{model}_example.npz", time=time, robot_truth=robot,
                        map_truth=landmarks, prediction_mean=baseline, observations=observations,
                        **vars(result),
                    )
        print(f"Completed simulator seed {seed}", flush=True)

    summaries = summarize(rows)
    save_csv(output / "trials.csv", rows)
    save_csv(output / "summary.csv", summaries)
    save_csv(output / "time_series.csv", histories)
    representative_figures(output, examples, threshold)
    if suite:
        scaling_figure(output, summaries, models)
    (output / "environment.txt").write_text(
        f"{platform.platform()}\n{platform.processor()}\nPython {platform.python_version()}\n"
        f"NumPy {np.__version__}\nSciPy {scipy.__version__}\n"
        f"Matplotlib {matplotlib.__version__}\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true", help="Run the full particle and threshold sweeps.")
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--particles", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--seeds", type=int, nargs="+", help="Simulator seeds (default: 0 or 0-11 in suite mode).")
    parser.add_argument("--output", type=Path, default=Path("run_output"))
    args = parser.parse_args()
    if args.suite and (args.particles, args.threshold) != (DEFAULT_COUNT, DEFAULT_THRESHOLD):
        parser.error("--suite uses fixed particle counts and thresholds")
    models = list(MODELS) if args.model == "both" else [args.model]
    seeds = args.seeds if args.seeds is not None else (list(range(12)) if args.suite else [0])
    run_experiments(args.output, seeds, models, args.suite, args.particles, args.threshold)


if __name__ == "__main__":
    main()
