import json

import pandas as pd

# Data contract v3: the 2018-2022 release cohort and the columns we keep.
COHORT_START = pd.Timestamp("2018-01-01")
COHORT_END = pd.Timestamp("2022-12-31")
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
    """Apply the data contract's row drops in order and build the cleaned columns.

    Parameters
    ----------
    raw : pandas.DataFrame
        The raw Steam games data, as read from data/raw/steam_games.parquet.
        It must have every column in RAW_COLUMNS_NEEDED; extra columns are ignored.

    Returns
    -------
    cleaned : pandas.DataFrame
        One row per kept game, with the columns in CLEANED_COLUMNS.
        `total_reviews` is `positive + negative`, `n_languages` is the number of
        supported languages (uncapped), list columns are JSON strings and
        `release_date` is a "YYYY-MM-DD" string.
    ledger : pandas.DataFrame
        One row per dropped game, with columns `appID`, `name` and `reason`.

    Raises
    ------
    ValueError
        If `raw` is missing any column in RAW_COLUMNS_NEEDED.

    Notes
    -----
    Rows are dropped in this order, and each dropped row is counted under the
    first rule it fails:

    1. `positive` or `negative` is missing.
    2. Duplicate `appID` (the first occurrence is kept).
    3. `release_date` cannot be parsed.
    4. Released outside 2018-01-01 to 2022-12-31 (both ends kept).

    Examples
    --------
    >>> cleaned, ledger = clean_data(pd.read_parquet("data/raw/steam_games.parquet"))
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
