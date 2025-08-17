import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def load_results(run_dir, output_file="accuracy_results.json"):
    result_path = os.path.join(run_dir, "output", output_file)
    if not os.path.exists(result_path):
        print(f"Warning: {result_path} not found, skipping...")
        return None
    with open(result_path, "r") as f:
        data = json.load(f)
    return sorted(data, key=lambda x: x["training_time"])

def aggregate_runs(runs, x_key, y_key, interp_steps=None):
    all_xs = []
    all_ys = []

    for run in runs:
        x = np.array([entry[x_key] for entry in run])
        y = np.array([entry[y_key] for entry in run])

        if interp_steps is not None:
            # Interpolate only inside run's valid range
            y_interp = np.full_like(interp_steps, np.nan, dtype=float)
            mask = (interp_steps >= x.min()) & (interp_steps <= x.max())
            y_interp[mask] = np.interp(interp_steps[mask], x, y)
            x = interp_steps
            y = y_interp

        all_xs.append(x)
        all_ys.append(y)

    all_ys = np.array(all_ys)
    mean_y = np.nanmean(all_ys, axis=0)  # Ignore NaNs
    std_y = np.nanstd(all_ys, axis=0)    # Ignore NaNs
    return x, mean_y, std_y, all_ys

def plot_with_variance(methods_data, x_key, y_key, xlabel, ylabel, title, save_path, show_individual=False):
    plt.figure(figsize=(10, 6))

    colors = plt.cm.get_cmap("tab10")

    for idx, (method_name, runs) in enumerate(methods_data.items()):
        # Use a shared interpolation base if x_key is not guaranteed aligned
        all_x_values = sorted(set(x for run in runs for x in [entry[x_key] for entry in run]))
        interp_x = np.linspace(min(all_x_values), max(all_x_values), num=200)

        x, mean_y, std_y, all_ys = aggregate_runs(runs, x_key, y_key, interp_steps=interp_x)

        color = colors(idx % 10)
        label = f"{method_name} (n={len(runs)})"

        if show_individual:
            for y in all_ys:
                plt.plot(x, y, color=color, alpha=0.2)

        plt.plot(x, mean_y, label=label, color=color)
        plt.fill_between(x, mean_y - std_y, mean_y + std_y, alpha=0.3, color=color)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", required=True,
                        help="List of method specs in the form name:path_to_run1,path_to_run2,...")
    parser.add_argument("--output_file", type=str, default="accuracy_results.json",
                        help="Name of the accuracy file")
    parser.add_argument("--title", type=str, default="Accuracy Comparison")
    parser.add_argument("--output_prefix", type=str, default="Plots/plot",
                        help="Prefix path for saving plots (no extension)")
    parser.add_argument("--show_individual", action="store_true",
                        help="Show individual runs in faint lines")

    args = parser.parse_args()

    methods_data = defaultdict(list)

    for method_spec in args.methods:
        try:
            name, run_paths = method_spec.split(":")
            run_dirs = run_paths.split(",")
        except ValueError:
            raise ValueError("Each --methods entry must be in the format 'name:run1,run2,...'")

        for run_dir in run_dirs:
            results = load_results(run_dir, args.output_file)
            if results:
                methods_data[name].append(results)

    # Plot: Accuracy vs Training Time
    plot_with_variance(
        methods_data,
        x_key="training_time",
        y_key="accuracy",
        xlabel="Training Time (seconds)",
        ylabel="Accuracy",
        title=args.title + " — Accuracy vs Time",
        save_path=args.output_prefix + "_time.png",
        show_individual=args.show_individual
    )

    # Plot: Accuracy vs Global Step
    plot_with_variance(
        methods_data,
        x_key="global_step",
        y_key="accuracy",
        xlabel="Global Step",
        ylabel="Accuracy",
        title=args.title + " — Accuracy vs Step",
        save_path=args.output_prefix + "_steps.png",
        show_individual=args.show_individual
    )

if __name__ == "__main__":
    main()

