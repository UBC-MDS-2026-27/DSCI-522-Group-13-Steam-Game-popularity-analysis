import click
import pytest
import numpy as np
import pandas as pd

from fit_model import prepare_features, safe, validate_split, make_results_figure, fit_model

@pytest.fixture
def test_games():
    return pd.DataFrame({
        "release_date": ["2018-01-01", "2018-01-11", "2020-06-15"],
        "n_languages": [1, 10, 25],
        "price": [0.0, 9.99, 59.99],
        "genres": ['["Action"]', '["Indie"]', '["RPG"]'],
        "categories": ['["Single-player"]'] * 3,
        "total_reviews": [0, 9, 99],
    })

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


# CITATION: AI (Claude) was used to assist in the writing of the tests for the below functions: as they were already present in the script before milestone 3

### FUNCTION:
### Tests for safe()

# normal: passes a true/false result through unchanged
def test_safe_passes_bool_through(test_games):
    assert safe(lambda d: True)(test_games) is True

# normal: passes a list of results through unchanged
def test_safe_passes_list_through(test_games):
    assert safe(lambda d: [True, False])(test_games) == [True, False]

# edge: empty list of results
def test_safe_empty_list(test_games):
    assert safe(lambda d: [])(test_games) == []

# error: check crashes on a missing column, counts as a failed check
def test_safe_error_becomes_failed_check(test_games):
    assert safe(lambda d: d["no_such_column"])(test_games) == [False]


### FUNCTION:
### Tests for validate_split()

def make_split(n, first_id, seed):
    """n games that pass validate_split, with appIDs first_id, first_id+1, ..."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "appID": range(first_id, first_id + n),
        "name": [f"Game {i}" for i in range(n)],
        "release_date": [["2018-03-01", "2019-07-15", "2020-11-30", "2021-05-05", "2022-09-09"][i % 5] for i in range(n)],
        "price": rng.choice([0.0, 4.99, 9.99, 19.99, 59.99], size=n),
        "supported_languages": [['["English"]', '["English", "French"]'][i % 2] for i in range(n)],
        "categories": [['["Single-player"]', '["Multi-player", "Steam Trading Cards"]', '["Single-player", "Steam Achievements"]'][i % 3] for i in range(n)],
        "genres": [['["Action"]', '["Indie", "Casual"]', '["RPG", "Adventure"]', '["Strategy"]'][i % 4] for i in range(n)],
        "n_languages": rng.integers(1, 15, size=n),
        "total_reviews": rng.integers(0, 40, size=n),
    })

@pytest.fixture
def train_split():
    return make_split(40, first_id=1, seed=1)

@pytest.fixture
def test_split():
    return make_split(10, first_id=1001, seed=2)

# normal: valid train data passes, including the target checks
def test_validate_train_passes(train_split, test_split):
    assert validate_split(train_split, "train", test_split, check_target=True) is None

# normal: valid test data passes
def test_validate_test_passes(train_split, test_split):
    assert validate_split(test_split, "test", train_split) is None

# edge: price exactly at the 1200 limit passes
def test_validate_price_at_limit(train_split, test_split):
    train_split.loc[0, "price"] = 1200
    assert validate_split(train_split, "train", test_split) is None

# edge: broken target only fails when check_target is on
@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_validate_target_only_checked_when_asked(train_split, test_split):
    train_split["total_reviews"] = 0
    assert validate_split(train_split, "train", test_split) is None
    with pytest.raises(click.ClickException, match="total_reviews distribution"):
        validate_split(train_split, "train", test_split, check_target=True)

# error: same game in train and test
def test_validate_overlap(train_split, test_split):
    test_split.loc[0, "appID"] = train_split.loc[0, "appID"]
    with pytest.raises(click.ClickException, match="No game is in both train and test"):
        validate_split(train_split, "train", test_split)

# error: missing column
def test_validate_missing_column(train_split, test_split):
    with pytest.raises(click.ClickException, match="train failed validation"):
        validate_split(train_split.drop(columns=["price"]), "train", test_split)

# error: genre that is not in the known list
def test_validate_unknown_genre(train_split, test_split):
    train_split.loc[0, "genres"] = '["Not A Genre"]'
    with pytest.raises(click.ClickException, match="Genres are known levels"):
        validate_split(train_split, "train", test_split)


### FUNCTION:
### Tests for make_results_figure()

@pytest.fixture
def scored():
    test = pd.DataFrame({"total_reviews": [0, 2, 5, 50, 500]})
    y_pred = np.log1p(test["total_reviews"].to_numpy())   # perfect predictions
    return test, y_pred

# normal: figure and group table get saved
def test_figure_files_written(scored, tmp_path):
    make_results_figure(*scored, tmp_path)
    assert (tmp_path / "prediction_accuracy.png").exists()
    assert (tmp_path / "prediction_accuracy_by_group.csv").exists()

# normal: games land in the right groups
def test_figure_group_table(scored, tmp_path):
    make_results_figure(*scored, tmp_path)
    table = pd.read_csv(tmp_path / "prediction_accuracy_by_group.csv")
    assert table["group"].tolist() == ["0", "1–3", "4–10", "31–100", "301–1,000"]
    assert table["games"].sum() == 5
    assert table["predicted"].tolist() == pytest.approx(table["actual"].tolist())

# edge: every game in one group
def test_figure_single_group(tmp_path):
    test = pd.DataFrame({"total_reviews": [7, 8, 9]})
    make_results_figure(test, np.log1p([7, 8, 9]), tmp_path)
    table = pd.read_csv(tmp_path / "prediction_accuracy_by_group.csv")
    assert table["group"].tolist() == ["4–10"]
    assert table.loc[0, "games"] == 3

# error: fewer predictions than games
def test_figure_length_mismatch(scored, tmp_path):
    test, y_pred = scored
    with pytest.raises(ValueError):
        make_results_figure(test, y_pred[:3], tmp_path)


### FUNCTION:
### Tests for fit_model()

@pytest.fixture
def split_files(train_split, test_split, tmp_path):
    train_file, test_file = tmp_path / "train.csv", tmp_path / "test.csv"
    train_split.to_csv(train_file, index=False)
    test_split.to_csv(test_file, index=False)
    return train_file, test_file

# normal: metrics tables get saved with the right models and columns
def test_fit_writes_metrics(split_files, tmp_path):
    fit_model(*split_files, tmp_path, seed=123)
    cv = pd.read_csv(tmp_path / "cv_metrics.csv", index_col="model")
    test_metrics = pd.read_csv(tmp_path / "test_metrics.csv", index_col="model")
    assert cv.index.tolist() == ["Baseline (mean)", "Linear regression"]
    assert cv.columns.tolist() == ["RMSE", "MAE", "R²"]
    assert test_metrics.index.tolist() == ["Linear regression"]
    assert (cv[["RMSE", "MAE"]] >= 0).all().all()

# normal: same seed gives the same results
def test_fit_same_seed_same_results(split_files, tmp_path):
    fit_model(*split_files, tmp_path, seed=123)
    first = pd.read_csv(tmp_path / "cv_metrics.csv")
    fit_model(*split_files, tmp_path, seed=123)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "cv_metrics.csv"), first)

# edge: test set has a genre train never had
def test_fit_unseen_genre_in_test(train_split, test_split, tmp_path):
    test_split["genres"] = '["Sports"]'
    train_split.to_csv(tmp_path / "train.csv", index=False)
    test_split.to_csv(tmp_path / "test.csv", index=False)
    fit_model(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path, seed=123)
    assert (tmp_path / "test_metrics.csv").exists()

# error: bad data stops it before anything is saved
def test_fit_stops_on_bad_data(train_split, test_split, tmp_path):
    test_split.loc[0, "appID"] = train_split.loc[0, "appID"]
    train_split.to_csv(tmp_path / "train.csv", index=False)
    test_split.to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(click.ClickException):
        fit_model(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path, seed=123)
    assert not (tmp_path / "cv_metrics.csv").exists()