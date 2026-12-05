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

import json
from pathlib import Path

import click
import pandas as pd
from sklearn.model_selection import train_test_split

# --- Data contract v3 constants -------------------------------------------------
COHORT_START = pd.Timestamp("2018-01-01")
COHORT_END = pd.Timestamp("2022-12-31")
EXPECTED_COHORT_SIZE = 46_859
TEST_SIZE = 0.2
SEED = 1234
CLEANED_COLUMNS = [
    "appID",
    "name",
    "release_date",
    "price",
    "supported_languages",
    "categories",
    "genres",
    "n_languages",
    "total_reviews",
]
LIST_COLUMNS = ["supported_languages", "categories", "genres"]
RAW_COLUMNS_NEEDED = [
    "appID",
    "name",
    "release_date",
    "price",
    "supported_languages",
    "categories",
    "genres",
    "positive",
    "negative",
]


def to_list(value) -> list:
    """Return a list-column cell as a plain Python list ([] for missing values)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return list(value)


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the contract's row drops in order and build the cleaned columns.

    Returns (cleaned, ledger). The ledger has one row per dropped game with
    columns appID, name, reason. The drops run in the contract's order, so
    each dropped row is counted under the first rule it fails.
    """
    missing = set(RAW_COLUMNS_NEEDED) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing expected columns: {sorted(missing)}")

    df = raw[RAW_COLUMNS_NEEDED].copy()
    dropped = []

    def drop(mask: pd.Series, reason: str) -> pd.DataFrame:
        dropped.append(df.loc[mask, ["appID", "name"]].assign(reason=reason))
        return df.loc[~mask]

    # 1. Target inputs missing.
    df = drop(
        df["positive"].isna() | df["negative"].isna(), "positive/negative missing"
    )

    # 2. Duplicate appID: keep the first occurrence, drop the later ones.
    df = drop(df["appID"].duplicated(keep="first"), "duplicate appID")

    # 3. release_date unparseable.
    # format="mixed" accepts each row's own format (e.g. "Oct 21, 2008" or
    # "2008-10-21"); anything it cannot read becomes NaT.
    parsed = pd.to_datetime(df["release_date"], format="mixed", errors="coerce")
    df = df.assign(release_date=parsed)
    df = drop(df["release_date"].isna(), "release_date unparseable")

    # 4. Released outside the 2018-2022 cohort (both ends inclusive).
    in_cohort = df["release_date"].between(COHORT_START, COHORT_END)
    df = drop(~in_cohort, "released outside 2018-2022")

    # Target and derived count.
    df["total_reviews"] = (df["positive"] + df["negative"]).astype("int64")
    for col in LIST_COLUMNS:
        df[col] = df[col].map(to_list)
    # Uncapped count; the cap at 10 is applied when building the feature matrix.
    df["n_languages"] = df["supported_languages"].map(len)

    # CSV cannot hold lists, so store each list as a JSON string, e.g. ["Action", "Indie"].
    # Read back in Python with json.loads, or in R with jsonlite::fromJSON.
    for col in LIST_COLUMNS:
        df[col] = df[col].map(json.dumps)
    df["release_date"] = df["release_date"].dt.strftime("%Y-%m-%d")

    ledger = pd.concat(dropped, ignore_index=True)
    return df[CLEANED_COLUMNS].reset_index(drop=True), ledger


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
