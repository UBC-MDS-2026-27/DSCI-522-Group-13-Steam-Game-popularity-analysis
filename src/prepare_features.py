import numpy as np
import pandas as pd


def prepare_features(df):
    """Split a train or test DataFrame into model features and a log target.

    Parameters
    ----------
    df : pandas.DataFrame
        One split of the processed Steam games data. Must have the columns
        `total_reviews`, `n_languages` and `release_date` (as YYYY-MM-DD).

    Returns
    -------
    X : pandas.DataFrame
        `df` without `total_reviews`, with `n_languages` clipped to at most 10
        and a new `release_day` column: days since 2018-01-01.
    y : pandas.Series
        log1p of `total_reviews`.

    Raises
    ------
    KeyError
        If one of the required columns is missing.
    ValueError
        If a `release_date` is not a YYYY-MM-DD date.

    Notes
    -----
    `df` itself is not changed.

    Examples
    --------
    >>> X_train, y_train = prepare_features(train)
    """
    # transform response variable to log1p
    X = df.drop(columns=["total_reviews"])
    y = np.log1p(df["total_reviews"])

    # Transform the data to fit contract. Clip number of languages to a max of 10, and calculate release day.
    X["n_languages"] = X["n_languages"].clip(upper=10)
    X["release_day"] = (
        pd.to_datetime(X["release_date"], format="%Y-%m-%d")
        - pd.Timestamp("2018-01-01")
    ).dt.days

    return X, y
