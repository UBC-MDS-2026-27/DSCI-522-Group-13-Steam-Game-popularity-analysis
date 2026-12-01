"""
A script that fits the models
"""
import click
from pathlib import Path
import pandas as pd

def fitModel(train_file, test_file, results_dir, seed):
    # Load cleaned data from resulted from cleaning script
    train = pd.read_csv(train_file)
    train.shape

    import numpy as np

    #transform response variable to log1p
    X_train = train.drop(columns=["total_reviews"])
    y_train = np.log1p(train["total_reviews"])

    # Transform the data to fit contract. Clip number of languages to a max of 10, and calculate release day.
    X_train["n_languages"] = X_train["n_languages"].clip(upper=10)
    X_train["release_day"] = (pd.to_datetime(X_train["release_date"]) - pd.Timestamp("2018-01-01")).dt.days

    # Preprocessing
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import StandardScaler

    list_encoder = CountVectorizer(
        token_pattern=r'"([^"]+)"', # This keeps multi word labels
        lowercase=False,
        binary=True,
        min_df=0.01,
        stop_words=["Steam Trading Cards"],
    )

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), ["price", "n_languages", "release_day"]),
        ("genre", list_encoder, "genres"),
        ("category", list_encoder, "categories"),
    ])

    # Model and evaluation
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_validate
    from sklearn.pipeline import make_pipeline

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

    cv_results = {}
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=5, scoring=scoring)
        cv_results[name] = {
            "RMSE": -scores["test_RMSE"].mean(),
            "MAE": -scores["test_MAE"].mean(),
            "R²": scores["test_R²"].mean(),
        }

    cv_results = pd.DataFrame(cv_results).T.round(3)

    # Fit on the final test set

    from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

    pipe.fit(X_train, y_train)

    # Read and transform test data in same way as training data was
    test = pd.read_csv(test_file)
    X_test = test.drop(columns=["total_reviews"])
    y_test = np.log1p(test["total_reviews"])
    X_test["n_languages"] = X_test["n_languages"].clip(upper=10)
    X_test["release_day"] = (pd.to_datetime(X_test["release_date"]) - pd.Timestamp("2018-01-01")).dt.days

    y_pred = pipe.predict(X_test)

    test_results = pd.DataFrame({
        "RMSE": [root_mean_squared_error(y_test, y_pred)],
        "MAE": [mean_absolute_error(y_test, y_pred)],
        "R²": [r2_score(y_test, y_pred)],
    }, index=["Linear regression"]).round(3)

    # Numbers quoted in the text below
    cv_base = cv_results.loc["Baseline (mean)"]
    cv_lr = cv_results.loc["Linear regression"]
    test_lr = test_results.loc["Linear regression"]
    error_factor = np.exp(test_lr["MAE"])  # MAE on the log scale -> multiplicative error

    # Make the results dataframe
    pd.concat(
        {"Cross-validation": cv_results, "Test set": test_results},
        names=["Evaluated on", "Model"],
    ) + 0.0  # turns the baseline's rounded R² of -0.000 into 0.000

def makeResultsFigure(test, y_pred, results_dir):
    #| code-fold: true
    import altair as alt

    # > Citation Claude Opus 5.5 was used for this visualization

    # Group test games by their actual number of reviews.
    # Groups are about half a power of ten wide, so they are evenly spaced on a log scale.
    edges = [-1, 0, 3, 10, 30, 100, 300, 1000, 3000, np.inf]
    review_group = pd.cut(
        test["total_reviews"],
        bins=edges,
        labels=["0", "1–3", "4–10", "11–30", "31–100", "101–300", "301–1,000", "1,001–3,000", "3,001+"],
    )

    predictions = pd.DataFrame({
        "group": review_group,
        "actual": test["total_reviews"],
        "predicted": np.expm1(y_pred),  # back to review counts
    })

    group_summary = predictions.groupby("group", observed=True).agg(
        games=("actual", "size"),
        actual=("actual", "median"),
        predicted=("predicted", "median"),
        predicted_low=("predicted", lambda p: p.quantile(0.25)),
        predicted_high=("predicted", lambda p: p.quantile(0.75)),
    )

    # TODO: make into downloaded visualization in /results

    # Numbers quoted in the text below
    lowest = group_summary.iloc[0]
    highest = group_summary.iloc[-1]

    #| code-fold: true
    alt.data_transformers.disable_max_rows()  # plot every test game (Altair's default limit is 5,000 rows)

    # One shared scale for every review axis, so the two panels line up.
    # symlog's default ticks bunch at the top, so place them at powers of ten.
    max_reviews = predictions[["actual", "predicted"]].max().max()
    scale = alt.Scale(type="symlog", domain=[0, max_reviews])
    axis = alt.Axis(values=[0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000],
                    labelExpr="format(datum.value, ',')")

    # (A) Every game, with the perfect-prediction line and the group boundaries
    scatter = alt.Chart(predictions[["actual", "predicted"]]).mark_circle(
        size=8, opacity=0.15, color="#1f77b4"
    ).encode(
        x=alt.X("actual", scale=scale, axis=axis, title="Actual reviews"),
        y=alt.Y("predicted", scale=scale, axis=axis, title="Predicted reviews"),
    )
    perfect = alt.Chart(pd.DataFrame({"reviews": [0, max_reviews]})).mark_line(
        color="black", strokeDash=[4, 4]
    ).encode(
        x=alt.X("reviews", scale=scale),
        y=alt.Y("reviews", scale=scale),
    )
    boundaries = alt.Chart(pd.DataFrame({"edge": [e + 0.5 for e in edges[1:-1]]})).mark_rule(
        color="grey", opacity=0.4
    ).encode(x=alt.X("edge", scale=scale))

    panel_a = (boundaries + scatter + perfect).properties(
        width=300, height=300, title="A. Every test game"
    )

    # (B) Group medians, with the middle 50% of predictions
    summary = group_summary.reset_index()
    summary["group"] = summary["group"].astype(str)
    medians = summary.melt(
        id_vars=["group", "games"], value_vars=["actual", "predicted"],
        var_name="type", value_name="reviews",
    )
    medians["type"] = medians["type"].str.capitalize()

    x_group = alt.X("group", sort=None, title="Actual reviews (grouped)", axis=alt.Axis(labelAngle=-45))
    spread = alt.Chart(summary).mark_rule(strokeWidth=3, opacity=0.4, color="#1f77b4").encode(
        x=x_group,
        y=alt.Y("predicted_low", scale=scale, axis=axis, title="Number of reviews"),
        y2="predicted_high",
    )
    dots = alt.Chart(medians).mark_point(filled=True, size=60, opacity=1).encode(
        x=x_group,
        y=alt.Y("reviews", scale=scale, axis=axis),
        color=alt.Color("type", title=None,
                        scale=alt.Scale(domain=["Actual", "Predicted"], range=["black", "#1f77b4"])),
        tooltip=[
            "group", "type",
            alt.Tooltip("reviews", format=",.0f", title="Median reviews"),
            alt.Tooltip("games", format=",", title="Games in group"),
        ],
    )

    panel_b = (spread + dots).properties(width=300, height=300, title="B. Grouped by actual reviews")

    fig_groups = (panel_a | panel_b).resolve_scale(y="shared")

    fig_groups.save(results_dir / "prediction_accuracy.png", scale_factor=2)

@click.command()
@click.option(
    "--train-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/processed/train.csv"),
    show_default=True,
    help="Training data CSV written by process_data.py.",
)
@click.option(
    "--test-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/processed/test.csv"),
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
    fitModel(train_file, test_file, results_dir, seed)


if __name__ == "__main__":
    main()
