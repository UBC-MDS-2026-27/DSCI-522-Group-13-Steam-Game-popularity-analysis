import pytest
import numpy as np
import pandas as pd

from src.prepare_features import prepare_features

### FUNCTION:
### Tests for prepare_features()


# normal: tests if language date is transformed
def test_prepare_clips_n_languages(test_games):
    X, y = prepare_features(test_games)
    assert X["n_languages"].tolist() == [1, 10, 10]


# normal: tests if release date is transformed
def test_prepare_release_day(test_games):
    X, y = prepare_features(test_games)
    assert X["release_day"].tolist() == [0, 10, 896]


# normal: tests if target gets log transformation
def test_prepare_target(test_games):
    X, y = prepare_features(test_games)
    assert "total_reviews" not in X.columns
    assert y.tolist() == pytest.approx(np.log([1, 10, 100]))


# normal: test if it changes the input dataframe
def test_prepare_does_not_change_input(test_games):
    before = test_games.copy()
    prepare_features(test_games)
    pd.testing.assert_frame_equal(test_games, before)


# edge: empty dataframe
def test_prepare_empty_frame(test_games):
    X, y = prepare_features(test_games.iloc[0:0])
    assert len(X) == 0 and len(y) == 0
    assert "release_day" in X.columns


# error: missing target row
def test_prepare_missing_target(test_games):
    with pytest.raises(KeyError):
        prepare_features(test_games.drop(columns=["total_reviews"]))


# error: if a date is not the correct format
def test_prepare_bad_date(test_games):
    test_games.loc[0, "release_date"] = "not a date"
    with pytest.raises(ValueError):
        prepare_features(test_games)
