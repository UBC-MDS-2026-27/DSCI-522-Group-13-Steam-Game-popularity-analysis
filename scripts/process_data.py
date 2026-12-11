"""Clean the raw Steam games dataset and split it (data contract v3).

Reads the raw parquet file written by scripts/download_data.py.

Outputs (all in --processed-dir, default data/processed/):
    steam_games_cleaned.csv      one row per game in the 2018-2022 cohort, contract columns only
    steam_games_drop_ledger.csv  every dropped row with the reason it was dropped
    steam_games_train.csv        80% of steam_games_cleaned.csv (seed 1234)
    steam_games_test.csv         20% of steam_games_cleaned.csv (seed 1234)

Usage (from the repository root):

    uv run python scripts/download_data.py
    uv run python scripts/process_data.py
    uv run python scripts/process_data.py --raw-file data/raw/steam_games.parquet
"""

import os
import sys
from pathlib import Path

import click
import pandas as pd
from sklearn.model_selection import train_test_split

# Add the repository root to the import path, so src/ can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.clean_data import clean_data

# Data contract v3 numbers used here; the cleaning rules live in src/clean_data.py.
EXPECTED_COHORT_SIZE = 46_859
TEST_SIZE = 0.2
SEED = 1234


@click.command()
@click.option(
    "--raw-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/raw/steam_games.parquet"),
    show_default=True,
    help="Raw parquet file written by download_data.py.",
)
@click.option(
    "--processed-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("data/processed"),
    show_default=True,
    help="Directory to write the cleaned, drop ledger, train and test CSVs to.",
)
@click.option(
    "--expected-cohort",
    type=int,
    default=EXPECTED_COHORT_SIZE,
    show_default=True,
    help="Stop if the cohort size differs from this (the data contract's number).",
)
def main(raw_file, processed_dir, expected_cohort):
    """Clean the raw Steam games data to data contract v3 and split it."""
    if not raw_file.exists():
        raise click.ClickException(
            f"{raw_file} does not exist. Run scripts/download_data.py first."
        )

    raw = pd.read_parquet(raw_file)
    click.echo(f"Read {len(raw):,} rows from {raw_file}")

    cleaned, ledger = clean_data(raw)

    click.echo(f"Dropped {len(ledger):,} rows; kept {len(cleaned):,}:")
    for reason, n in ledger["reason"].value_counts(sort=False).items():
        click.echo(f"  {reason}: {n:,}")

    # Stop rather than warn: a different cohort means the data or the rules
    # changed, and the contract says neither may change silently.
    if len(cleaned) != expected_cohort:
        raise click.ClickException(
            f"Cohort has {len(cleaned):,} games but the data contract says "
            f"{expected_cohort:,}. Check REVISION in download_data.py and the release_date parsing rule."
        )

    train, test = train_test_split(cleaned, test_size=TEST_SIZE, random_state=SEED)

    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_dir / "steam_games_cleaned.csv", index=False)
    ledger.to_csv(processed_dir / "steam_games_drop_ledger.csv", index=False)
    train.to_csv(processed_dir / "steam_games_train.csv", index=False)
    test.to_csv(processed_dir / "steam_games_test.csv", index=False)
    click.echo(
        f"Wrote steam_games_cleaned.csv, steam_games_drop_ledger.csv, "
        f"steam_games_train.csv ({len(train):,}) and steam_games_test.csv ({len(test):,}) to {processed_dir}"
    )


if __name__ == "__main__":
    main()
