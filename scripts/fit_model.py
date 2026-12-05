"""
A script that fits the models

Usage: uv run python scripts/fit_model.py --train-file data/processed/steam_games_train.csv --test-file data/processed/steam_games_test.csv --results-dir results
"""

from pathlib import Path

import altair as alt
import click
import numpy as np
import pandas as pd
import pointblank as pb
import json
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KNOWN_GENRES = {
    "360 Video",
    "Accounting",
    "Action",
    "Adventure",
    "Animation & Modeling",
    "Audio Production",
    "Casual",
    "Design & Illustration",
    "Documentary",
    "Early Access",
    "Education",
    "Episodic",
    "Free To Play",
    "Game Development",
    "Gore",
    "Indie",
    "Massively Multiplayer",
    "Movie",
    "Nudity",
    "Photo Editing",
    "RPG",
    "Racing",
    "Sexual Content",
    "Short",
    "Simulation",
    "Software Training",
    "Sports",
    "Strategy",
    "Tutorial",
    "Utilities",
    "Video Production",
    "Violent",
    "Web Publishing",
}  # list of known genres from the training dataset.


def safe(check):
    """Wrap a custom check so an error inside it counts as a failed check.

    pointblank's specially() doesn't catch errors, so without this a missing
    column or a text column would crash the script with a traceback instead
    of listing the failed check.
    """

    def run(d):
        try:
            return check(d)
        except Exception:
            return [False]

    return run


def validate_split(df, name, other, check_target=False):
    """Check train.csv or test.csv before fitting. `other` is the other split."""
    #   CITATION: Claude Code was used to guide through the writing of this method
    # check_target looks at how features relate to total_reviews, so only use it on train.
    # Running it on test would mean looking at the test target before evaluating.
    validation = (
        pb.Validate(data=df, tbl_name=name, label=f"{name} before fitting")
        .col_exists(
            columns=[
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
        )
        .col_vals_not_null(
            columns=[
                "appID",
                "release_date",
                "price",
                "supported_languages",
                "categories",
                "genres",
                "n_languages",
                "total_reviews",
            ]
        )
        .rows_distinct(columns_subset="appID")
        .col_vals_ge(columns=["price", "n_languages", "total_reviews"], value=0)
        .col_vals_regex(
            columns="release_date", pattern=r"^20(?:18|19|20|21|22)-\d{2}-\d{2}$"
        )
        .col_vals_regex(
            columns=["supported_languages", "categories", "genres"], pattern=r"^\[.*\]$"
        )
        # "not ... >= 0.9" so a NaN correlation (a constant column) passes instead of failing
        .specially(
            expr=safe(lambda d: bool(not d["appID"].isin(other["appID"]).any())),
            brief="No game is in both train and test",
        )
        .specially(
            expr=safe(
                lambda d: [
                    pd.api.types.is_numeric_dtype(d[c])
                    for c in ["appID", "price", "n_languages", "total_reviews"]
                ]
            ),
            brief="Numeric columns have numeric types",
        )
        .specially(
            expr=safe(lambda d: [bool(not d.isna().all(axis=1).any())]),
            brief="No fully empty rows",
        )
        .col_vals_le(columns="price", value=1200, brief="price is at most 1200")
        .specially(
            expr=safe(
                lambda d: [
                    set(json.loads(g)) <= KNOWN_GENRES for g in d["genres"].dropna()
                ]
            ),
            brief="Genres are known levels",
        )
    )
    if check_target:
        # Spearman catches any monotonic relationship, e.g. a copy of the raw review count.
        # Pearson against log reviews missed that.
        validation = (
            validation.specially(
                expr=safe(
                    lambda d: bool(not abs(d["price"].corr(d["n_languages"])) >= 0.9)
                ),
                brief="price and n_languages are not highly correlated with each other",
            )
            .specially(
                expr=safe(
                    lambda d: [
                        bool(
                            not abs(d["total_reviews"].corr(d[c], method="spearman"))
                            >= 0.9
                        )
                        for c in ["price", "n_languages"]
                    ]
                ),
                brief="price and n_languages are not suspiciously correlated with the target",
            )
            .specially(
                # Training data: 16.7% of games have 0 reviews, median 14.
                # The limits leave room for normal changes but catch a broken target.
                expr=safe(
                    lambda d: [
                        bool(
                            (d["total_reviews"] == 0).mean() < 0.5
                            and 5 <= d["total_reviews"].median() <= 50
                        )
                    ]
                ),
                brief="total_reviews distribution looks as expected",
            )
        )
    validation = validation.interrogate()

    # Stop with a list of the failed checks
    failed = [
        f"- Step {step.i}: {step.brief or step.autobrief} "
        f"({'could not run' if step.n_failed is None else f'{step.n_failed:,} failing'})"
        for step in validation.validation_info
        if not step.all_passed
    ]
    if failed:
        raise click.ClickException(f"{name} failed validation:\n" + "\n".join(failed))


def fit_model(train_file, test_file, results_dir, seed):
    """Validate the splits, cross-validate and test the models, and save the results."""
    # Load cleaned data from resulted from cleaning script
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    validate_split(train, train_file.name, test, check_target=True)
    validate_split(test, test_file.name, train)

    # transform response variable to log1p
    X_train = train.drop(columns=["total_reviews"])
    y_train = np.log1p(train["total_reviews"])

    # Transform the data to fit contract. Clip number of languages to a max of 10, and calculate release day.
    X_train["n_languages"] = X_train["n_languages"].clip(upper=10)
    X_train["release_day"] = (
        pd.to_datetime(X_train["release_date"]) - pd.Timestamp("2018-01-01")
    ).dt.days

    # Preprocessing
    list_encoder = CountVectorizer(
        token_pattern=r'"([^"]+)"',  # This keeps multi word labels
        lowercase=False,
        binary=True,
        min_df=0.01,
        stop_words=["Steam Trading Cards"],
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), ["price", "n_languages", "release_day"]),
            ("genre", list_encoder, "genres"),
            ("category", list_encoder, "categories"),
        ]
    )

    # Model and evaluation
    pipe = make_pipeline(preprocessor, LinearRegression())

    models = {
        "Baseline (mean)": DummyRegressor(),
        "Linear regression": pipe,
    }

    scoring = {
        "RMSE": "neg_root_mean_squared_error",
        "MAE": "neg_mean_absolute_error",
        "R²": "r2",
    }

    # Shuffle the folds so --seed controls which games land in each fold
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    cv_results = {}
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {
            "RMSE": -scores["test_RMSE"].mean(),
            "MAE": -scores["test_MAE"].mean(),
            "R²": scores["test_R²"].mean(),
        }

    # + 0.0 turns the baseline's rounded R² of -0.000 into 0.000
    cv_results = pd.DataFrame(cv_results).T.round(3) + 0.0

    # Fit on the final test set

    pipe.fit(X_train, y_train)

    # Read and transform test data in same way as training data was
    X_test = test.drop(columns=["total_reviews"])
    y_test = np.log1p(test["total_reviews"])
    X_test["n_languages"] = X_test["n_languages"].clip(upper=10)
    X_test["release_day"] = (
        pd.to_datetime(X_test["release_date"]) - pd.Timestamp("2018-01-01")
    ).dt.days

    y_pred = pipe.predict(X_test)

    test_results = pd.DataFrame(
        {
            "RMSE": [root_mean_squared_error(y_test, y_pred)],
            "MAE": [mean_absolute_error(y_test, y_pred)],
            "R²": [r2_score(y_test, y_pred)],
        },
        index=["Linear regression"],
    ).round(3)

    cv_results.to_csv(results_dir / "cv_metrics.csv", index_label="model")
    test_results.to_csv(results_dir / "test_metrics.csv", index_label="model")

    make_results_figure(test, y_pred, results_dir)


def make_results_figure(test, y_pred, results_dir):
    """Save the predicted-vs-actual figure and its grouped summary table."""
    # > Citation Claude Opus 5.5 was used for this visualization

    # Group test games by their actual number of reviews.
    # Groups are about half a power of ten wide, so they are evenly spaced on a log scale.
    edges = [-1, 0, 3, 10, 30, 100, 300, 1000, 3000, np.inf]
    review_group = pd.cut(
        test["total_reviews"],
        bins=edges,
        labels=[
            "0",
            "1–3",
            "4–10",
            "11–30",
            "31–100",
            "101–300",
            "301–1,000",
            "1,001–3,000",
            "3,001+",
        ],
    )

    predictions = pd.DataFrame(
        {
            "group": review_group,
            "actual": test["total_reviews"],
            "predicted": np.expm1(y_pred),  # back to review counts
        }
    )

    group_summary = predictions.groupby("group", observed=True).agg(
        games=("actual", "size"),
        actual=("actual", "median"),
        predicted=("predicted", "median"),
        predicted_low=("predicted", lambda p: p.quantile(0.25)),
        predicted_high=("predicted", lambda p: p.quantile(0.75)),
    )

    # The report quotes the lowest and highest groups from this table
    group_summary.to_csv(results_dir / "prediction_accuracy_by_group.csv")

    alt.data_transformers.disable_max_rows()  # plot every test game (Altair's default limit is 5,000 rows)

    # One shared scale for every review axis, so the two panels line up.
    # symlog's default ticks bunch at the top, so place them at powers of ten.
    max_reviews = predictions[["actual", "predicted"]].max().max()
    scale = alt.Scale(type="symlog", domain=[0, max_reviews])
    axis = alt.Axis(
        values=[0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000],
        labelExpr="format(datum.value, ',')",
    )

    # (A) Every game, with the perfect-prediction line and the group boundaries
    scatter = (
        alt.Chart(predictions[["actual", "predicted"]])
        .mark_circle(size=8, opacity=0.15, color="#1f77b4")
        .encode(
            x=alt.X("actual", scale=scale, axis=axis, title="Actual reviews"),
            y=alt.Y("predicted", scale=scale, axis=axis, title="Predicted reviews"),
        )
    )
    perfect = (
        alt.Chart(pd.DataFrame({"reviews": [0, max_reviews]}))
        .mark_line(color="black", strokeDash=[4, 4])
        .encode(
            x=alt.X("reviews", scale=scale),
            y=alt.Y("reviews", scale=scale),
        )
    )
    boundaries = (
        alt.Chart(pd.DataFrame({"edge": [e + 0.5 for e in edges[1:-1]]}))
        .mark_rule(color="grey", opacity=0.4)
        .encode(x=alt.X("edge", scale=scale))
    )

    panel_a = (boundaries + scatter + perfect).properties(
        width=300, height=300, title="A. Every test game"
    )

    # (B) Group medians, with the middle 50% of predictions
    summary = group_summary.reset_index()
    summary["group"] = summary["group"].astype(str)
    medians = summary.melt(
        id_vars=["group", "games"],
        value_vars=["actual", "predicted"],
        var_name="type",
        value_name="reviews",
    )
    medians["type"] = medians["type"].str.capitalize()

    x_group = alt.X(
        "group",
        sort=None,
        title="Actual reviews (grouped)",
        axis=alt.Axis(labelAngle=-45),
    )
    spread = (
        alt.Chart(summary)
        .mark_rule(strokeWidth=3, opacity=0.4, color="#1f77b4")
        .encode(
            x=x_group,
            y=alt.Y("predicted_low", scale=scale, axis=axis, title="Number of reviews"),
            y2="predicted_high",
        )
    )
    dots = (
        alt.Chart(medians)
        .mark_point(filled=True, size=60, opacity=1)
        .encode(
            x=x_group,
            y=alt.Y("reviews", scale=scale, axis=axis),
            color=alt.Color(
                "type",
                title=None,
                scale=alt.Scale(
                    domain=["Actual", "Predicted"], range=["black", "#1f77b4"]
                ),
            ),
            tooltip=[
                "group",
                "type",
                alt.Tooltip("reviews", format=",.0f", title="Median reviews"),
                alt.Tooltip("games", format=",", title="Games in group"),
            ],
        )
    )

    panel_b = (spread + dots).properties(
        width=300, height=300, title="B. Grouped by actual reviews"
    )

    fig_groups = (panel_a | panel_b).resolve_scale(y="shared")

    fig_groups.save(results_dir / "prediction_accuracy.png", scale_factor=2)


@click.command()
@click.option(
    "--train-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/processed/steam_games_train.csv"),
    show_default=True,
    help="Training data CSV written by process_data.py.",
)
@click.option(
    "--test-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/processed/steam_games_test.csv"),
    show_default=True,
    help="Test data CSV written by process_data.py.",
)
@click.option(
    "--results-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("results"),
    show_default=True,
    help="Directory to write metrics tables (.csv) and figures (.png) to.",
)
@click.option(
    "--seed",
    type=int,
    default=1234,
    show_default=True,
    help="Random seed for the cross-validation folds.",
)
def main(train_file, test_file, results_dir, seed):
    """Fit the baseline and linear regression, and save metrics and figures to --results-dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    fit_model(train_file, test_file, results_dir, seed)


if __name__ == "__main__":
    main()
