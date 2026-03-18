"""
F1 vs Inference Time tradeoff plots.

Reads from results/eval_results.json. Generates tightly-styled plots
matching the format used in the NSF proposal (Figure 5).

Usage:
    python plots/plot_f1_vs_time.py
"""

import os
import sys
import json
import matplotlib.pyplot as plt
import yaml

# ===============================
# LOAD CONFIG
# ===============================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

RESULTS_PATH = os.path.join(PROJECT_ROOT, config["results_dir"], "eval_results.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, config.get("plots_dir", "plots/output"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# LOAD RESULTS
# ===============================

def load_results():
    if not os.path.exists(RESULTS_PATH):
        print(f"ERROR: No cached results at {RESULTS_PATH}")
        print("Run 'python evaluation/run_eval.py' first.")
        sys.exit(1)
    with open(RESULTS_PATH, "r") as f:
        return json.load(f)

# ===============================
# PLOTTING (NSF proposal style)
# ===============================

SIZES = ["n", "s", "m", "l"]
SIZE_MARKERS = {"n": "N", "s": "S", "m": "M", "l": "L"}

plt.rcParams.update({
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "font.size": 12,
    "font.family": "sans-serif",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def get_data(results, dataset, split, prefix):
    """Extract (times, f1s) for a model family, ordered N→L."""
    times, f1s = [], []
    for s in SIZES:
        key = f"{prefix}{s}_{dataset}_{split}"
        if key not in results:
            return None, None
        times.append(results[key]["avg_inference_ms"])
        f1s.append(results[key]["f1"])
    return times, f1s


def plot_panel(ax, v8_time, v8_f1, v26_time, v26_f1, title, y_min, y_max):
    """Draw one subplot panel with both model families."""
    # v26
    if v26_time and v26_f1:
        ax.plot(v26_time, v26_f1, "-o", color="#033C5A", linewidth=2, markersize=6, label="YOLOv26")
        for i, s in enumerate(SIZES):
            ax.annotate(SIZE_MARKERS[s], (v26_time[i], v26_f1[i]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9, color="#033C5A")

    # v8
    if v8_time and v8_f1:
        ax.plot(v8_time, v8_f1, "--o", color="#FFC72C", linewidth=2, markersize=6, label="YOLOv8")
        for i, s in enumerate(SIZES):
            ax.annotate(SIZE_MARKERS[s], (v8_time[i], v8_f1[i]),
                        textcoords="offset points", xytext=(6, -10), fontsize=9, color="#B8860B")

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Avg Inference Time (ms)")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(loc="best", fontsize=9)


def main():
    results = load_results()
    print(f"Loaded {len(results)} results\n")

    # Determine y-axis ranges from data
    scenarios = [
        ("trafficcam", "low", "Light Traffic"),
        ("trafficcam", "high", "Heavy Traffic"),
        ("dawn", "high", "Bad Weather"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (dataset, split, title) in enumerate(scenarios):
        v8_t, v8_f1 = get_data(results, dataset, split, "yolov8")
        v26_t, v26_f1 = get_data(results, dataset, split, "yolo26")

        if v8_f1 is None and v26_f1 is None:
            axes[idx].text(0.5, 0.5, f"No data for\n{dataset}/{split}",
                           ha="center", va="center", transform=axes[idx].transAxes)
            axes[idx].set_title(title, fontweight="bold")
            continue

        # Auto y-axis range with padding
        all_f1 = [f for f in (v8_f1 or []) + (v26_f1 or []) if f is not None]
        y_min = max(0, min(all_f1) - 0.05)
        y_max = min(1.0, max(all_f1) + 0.05)

        plot_panel(axes[idx], v8_t, v8_f1, v26_t, v26_f1, title, y_min, y_max)

    plt.suptitle("F1 Score vs Inference Time — Model Scaling Analysis", fontweight="bold", y=1.02)
    plt.tight_layout()

    for ext in ["png", "pdf"]:
        path = os.path.join(OUTPUT_DIR, f"f1_vs_time_combined.{ext}")
        plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: f1_vs_time_combined.png / .pdf → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
