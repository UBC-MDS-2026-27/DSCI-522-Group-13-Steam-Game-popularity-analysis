"""Generate exploratory figures and summary statistics from training data.

Usage: uv run python scripts/eda.py --train-file data/processed/steam_games_train.csv --results-dir results
"""

from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@click.command()
@click.option(
    "--train-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("data/processed/steam_games_train.csv"),
    show_default=True,
    help="Path to the training dataset produced by process_data.py.",
)
@click.option(
    "--results-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("results"),
    show_default=True,
    help="Directory for saving EDA figures and tables.",
)
def main(train_file, results_dir):
    """Generate and save exploratory analysis results."""

    results_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_file)

    # 1. Summary statistics
    summary = train[["price", "n_languages", "total_reviews"]].describe().T

    summary = summary.rename(
        index={
            "price": "Price (USD)",
            "n_languages": "Supported languages (count)",
            "total_reviews": "Total reviews (count)",
        },
        columns={
            "count": "N",
            "mean": "Mean",
            "std": "SD",
            "min": "Min",
            "25%": "Q1",
            "50%": "Median",
            "75%": "Q3",
            "max": "Max",
        },
    )

    summary["N"] = summary["N"].astype(int)
    summary.index.name = "Variable"
    summary.round(2).to_csv(results_dir / "training_summary.csv")

    # 2. Distribution of total reviews
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        np.log1p(train["total_reviews"]),
        bins=60,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_xlabel("log(1 + total reviews)")
    ax.set_ylabel("Number of games")

    fig.savefig(
        results_dir / "review_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 3. Supported languages and review counts
    language_group = pd.cut(
        train["n_languages"],
        bins=[-1, 0, 1, 3, 10, np.inf],
        labels=["0", "1", "2–3", "4–10", "11+"],
    )

    by_language = train.groupby(language_group, observed=False)["total_reviews"].agg(
        ["median", "size"]
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        by_language.index.astype(str),
        by_language["median"],
    )

    for bar, n in zip(bars, by_language["size"]):
        ax.annotate(
            f"n={n:,}",
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )

    ax.set_xlabel("Number of supported languages")
    ax.set_ylabel("Median total reviews per game")
    ax.set_ylim(0, by_language["median"].max() * 1.25)

    fig.savefig(
        results_dir / "language_reviews.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    click.echo(f"EDA results saved to {results_dir}")


if __name__ == "__main__":
    main()
