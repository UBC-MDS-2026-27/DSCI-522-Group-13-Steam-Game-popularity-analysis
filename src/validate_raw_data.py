from pathlib import Path

import click
import pandas as pd
import pointblank as pb


def validate_raw_data(path: Path) -> None:
    """Check the downloaded parquet file before anything else uses it.

    Parameters
    ----------
    path : pathlib.Path
        Path to the raw Steam games parquet file.

    Returns
    -------
    None
        Returns nothing if every check passes.

    Raises
    ------
    click.ClickException
        If the file is not a readable parquet file, or if any check fails:
        a required column is missing, `appID` has missing values,
        `price`, `positive` or `negative` is negative, or the data has no rows.

    Notes
    -----
    Missing values in `price`, `positive` and `negative` are allowed.

    Examples
    --------
    >>> validate_raw_data(Path("data/raw/steam_games.parquet"))
    """
    #   CITATION: Claude Code was used to guide through the writing of this method
    try:
        raw = pd.read_parquet(path)
    except Exception as e:
        raise click.ClickException(
            f"{path} is not a readable parquet file: {e}\n"
            "Run again with --force-download to replace it."
        )

    validation = (
        pb.Validate(data=raw, tbl_name=path.name, label="Raw data after download")
        .col_exists(
            columns=[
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
        )
        .col_vals_not_null(columns="appID")
        .col_vals_ge(columns=["price", "positive", "negative"], value=0, na_pass=True)
        .specially(expr=lambda d: len(d) > 0, brief="Data has at least one row")
        .interrogate()
    )

    # Stop with a list of the failed checks
    failed = [
        f"- Step {step.i}: {step.brief or step.autobrief} "
        f"({'could not run' if step.n_failed is None else f'{step.n_failed:,} failing'})"
        for step in validation.validation_info
        if not step.all_passed
    ]
    if failed:
        raise click.ClickException(
            f"{path.name} failed validation:\n"
            + "\n".join(failed)
            + "\nRun again with --force-download to replace it."
        )
