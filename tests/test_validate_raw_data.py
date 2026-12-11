import click
import pandas as pd
import pytest

from src.validate_raw_data import validate_raw_data


def make_valid_dataframe():
    return pd.DataFrame(
        {
            "appID": [1, 2],
            "name": ["Game A", "Game B"],
            "release_date": ["2020-01-01", "2021-01-01"],
            "price": [10.0, 20.0],
            "supported_languages": ["English", "English"],
            "categories": ["Action", "Adventure"],
            "genres": ["Action", "Adventure"],
            "positive": [100, 200],
            "negative": [10, 20],
        }
    )


@pytest.fixture
def write_parquet(tmp_path):
    def _write(df):
        path = tmp_path / "steam.parquet"
        df.to_parquet(path)
        return path

    return _write


### FUNCTION:
### Tests for validate_raw_data()

# Normal cases


def test_validate_accepts_clean_data(write_parquet):
    validate_raw_data(write_parquet(make_valid_dataframe()))


def test_validate_accepts_extra_columns(write_parquet):
    df = make_valid_dataframe().assign(developer=["X", "Y"])

    validate_raw_data(write_parquet(df))


# Edge case (NaN is allowed, and 0 is the boundary of ">= 0")


def test_validate_accepts_nan_and_zero_values(write_parquet):
    df = make_valid_dataframe()
    df.loc[0, "price"] = float("nan")
    df["positive"] = 0

    validate_raw_data(write_parquet(df))


# Error


def test_validate_rejects_missing_column(write_parquet):
    df = make_valid_dataframe().drop(columns=["genres"])

    with pytest.raises(click.ClickException, match="failed validation"):
        validate_raw_data(write_parquet(df))
