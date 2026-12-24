"""Create a compact PNG from the published aggregate result table."""

from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    labels = [
        "RCAEval\nfault-type holdout",
        "RCAEval\nsystem holdout",
        "GAIA\nexternal",
        "Hotel v4.1\n7 valid cases",
    ]
    values = [0.8607, 0.8814, 0.1963, 3 / 7]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(labels, values, color=["#176B87", "#176B87", "#64CCC5", "#64CCC5"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Hit@1")
    ax.set_title("Reported P1 root-cause ranking results")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}", ha="center")
    fig.tight_layout()
    out = Path("docs/images/results_hit1.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)


if __name__ == "__main__":
    main()
