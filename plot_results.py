from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_PATH = Path("results/results.json")
PLOTS_DIR = Path("plots")


def plot_benchmark(name: str, baseline: float, tool_aug: float) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / f"{name.lower().replace('-', '_').replace(' ', '_')}.png"

    plt.figure(figsize=(6, 4), facecolor="#111111")
    ax = plt.gca()
    ax.set_facecolor("#111111")

    labels = ["without_tools", "with_tools"]
    values = [baseline, tool_aug]
    colors = ["#D9D9D9", "#7A3DB8"]  # gray, purple-ish like your screenshot

    ax.bar(labels, values, color=colors, edgecolor="#FFFFFF", linewidth=1.5)

    ax.set_ylim(0, 1)
    ax.set_title(name, color="white", fontsize=14, pad=12)
    ax.tick_params(axis="x", colors="white")
    ax.tick_params(axis="y", colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    for i, v in enumerate(values):
        ax.text(i, min(0.98, v + 0.03), f"{v:.2f}", ha="center", va="bottom", color="white")

    plt.tight_layout()
    plt.savefig(out, dpi=200, facecolor="#111111")
    plt.close()
    return out


def main() -> None:
    if not RESULTS_PATH.exists():
        raise SystemExit(f"Missing {RESULTS_PATH}. Run eval_runner.py first.")

    data = json.loads(RESULTS_PATH.read_text())
    benches = data.get("benchmarks", {})
    for name, res in benches.items():
        out = plot_benchmark(
            name=name,
            baseline=float(res.get("baseline_mean", 0.0)),
            tool_aug=float(res.get("tool_aug_mean", 0.0)),
        )
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

