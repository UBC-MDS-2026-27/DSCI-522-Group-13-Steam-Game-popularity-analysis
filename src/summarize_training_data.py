"""Generate descriptive statistics for Steam training data."""

import pandas as pd


def summarize_training_data(train: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive statistics for Steam games.

    Parameters
    ----------
    train : pandas.DataFrame
        Training data containing price, n_languages,
        and total_reviews columns.

    Returns
    -------
    pandas.DataFrame
        Summary statistics rounded to two decimal places.

    Raises
    ------
    TypeError
        If train is not a pandas DataFrame.
    ValueError
        If data is empty or required columns are missing
        or nonnumeric.
    """
    if not isinstance(train, pd.DataFrame):
        raise TypeError("train must be a pandas DataFrame")

    required = ["price", "n_languages", "total_reviews"]

    if train.empty:
        raise ValueError("Training data must not be empty")

    if any(col not in train.columns for col in required):
        raise ValueError("Missing required columns")

    if any(
        not pd.api.types.is_numeric_dtype(train[col])
        for col in required
    ):
        raise ValueError("Required columns must be numeric")

    summary = train[required].describe().T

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

    return summary.round(2)
