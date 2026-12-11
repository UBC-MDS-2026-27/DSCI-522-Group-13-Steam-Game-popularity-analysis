import json

import numpy as np
import pandas as pd
import pytest

from src.clean_data import CLEANED_COLUMNS, clean_data


def make_raw_dataframe():
    """Six games: two that pass every rule and one that fails each drop rule."""
    return pd.DataFrame(
        {
            "appID": [1, 2, 2, 3, 4, 5],
            "name": [
                "Kept A",
                "Kept B",
                "Duplicate",
                "Bad date",
                "Too old",
                "No reviews",
            ],
            "release_date": [
                "Jan 5, 2019",
                "2020-02-02",
                "2020-02-02",
                "not a date",
                "2015-01-01",
                "2021-06-01",
            ],
            "price": [0.0, 9.99, 9.99, 1.0, 1.0, 5.0],
            "supported_languages": [
                ["English"],
                ["English", "French"],
                ["English"],
                None,
                [],
                ["English"],
            ],
            "categories": [[], ["Single-player"], [], [], [], None],
            "genres": [["Indie"], [], [], [], [], []],
            "positive": [10, 5, 5, 1, 1, np.nan],
            "negative": [2, 1, 1, 1, 1, 1],
        }
    )


### FUNCTION:
### Tests for clean_data()

# Normal cases


def test_clean_data_keeps_valid_games_with_contract_columns():
    cleaned, _ = clean_data(make_raw_dataframe())

    assert list(cleaned.columns) == CLEANED_COLUMNS
    assert cleaned["appID"].tolist() == [1, 2]
    assert cleaned["total_reviews"].tolist() == [12, 6]
    assert cleaned["n_languages"].tolist() == [1, 2]
    assert cleaned["release_date"].tolist() == ["2019-01-05", "2020-02-02"]
    assert json.loads(cleaned.loc[1, "supported_languages"]) == ["English", "French"]


def test_clean_data_ledger_gives_reason_for_each_dropped_game():
    _, ledger = clean_data(make_raw_dataframe())

    assert list(ledger.columns) == ["appID", "name", "reason"]
    assert dict(zip(ledger["name"], ledger["reason"])) == {
        "No reviews": "positive/negative missing",
        "Duplicate": "duplicate appID",
        "Bad date": "release_date unparseable",
        "Too old": "released outside 2018-2022",
    }


# Edge case


def test_clean_data_keeps_games_on_cohort_boundary_dates():
    raw = make_raw_dataframe().iloc[[0, 1]].copy()
    raw["release_date"] = ["2018-01-01", "2022-12-31"]

    cleaned, ledger = clean_data(raw)

    assert cleaned["release_date"].tolist() == ["2018-01-01", "2022-12-31"]
    assert ledger.empty


# Error case


def test_clean_data_rejects_missing_column():
    raw = make_raw_dataframe().drop(columns="positive")

    with pytest.raises(ValueError, match="positive"):
        clean_data(raw)
