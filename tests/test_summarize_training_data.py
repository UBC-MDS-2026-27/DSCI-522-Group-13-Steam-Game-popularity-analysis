import pandas as pd
import pytest

from src.summarize_training_data import summarize_training_data


def test_summary_normal_statistics():
    train = pd.DataFrame(
        {
            "price": [0, 10, 20],
            "n_languages": [1, 2, 3],
            "total_reviews": [0, 5, 10],
        }
    )

    result = summarize_training_data(train)

    assert result.loc["Price (USD)", "Mean"] == 10
    assert result.loc["Total reviews (count)", "Median"] == 5
    assert result.shape == (3, 8)


def test_summary_normal_counts():
    train = pd.DataFrame(
        {
            "price": [2, 4],
            "n_languages": [1, 1],
            "total_reviews": [2, 8],
        }
    )

    result = summarize_training_data(train)

    assert result.loc["Price (USD)", "N"] == 2
    assert result.loc["Total reviews (count)", "Mean"] == 5
    assert result.loc["Price (USD)", "SD"] == 1.41


def test_summary_edge_single_row():
    train = pd.DataFrame(
        {
            "price": [0],
            "n_languages": [0],
            "total_reviews": [0],
        }
    )

    result = summarize_training_data(train)

    assert result.loc["Total reviews (count)", "Mean"] == 0
    assert result.loc["Price (USD)", "N"] == 1
    assert pd.isna(result.loc["Price (USD)", "SD"])


def test_summary_error_missing_columns():
    train = pd.DataFrame({"price": [1]})

    with pytest.raises(ValueError):
        summarize_training_data(train)


def test_summary_error_empty_data():
    train = pd.DataFrame(columns=["price", "n_languages", "total_reviews"])

    with pytest.raises(ValueError):
        summarize_training_data(train)


def test_summary_error_invalid_type():
    with pytest.raises(TypeError):
        summarize_training_data([1, 2, 3])
