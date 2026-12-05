"""Download the raw Steam games dataset from Hugging Face to data/raw/steam_games.parquet.

Usage (from the repository root):

    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --force-download
"""

import shutil
import urllib.request
from pathlib import Path

import click
import pandas as pd
import pointblank as pb

# Pinned to a commit SHA from the dataset's "History" tab on Hugging Face
# so every run downloads the same bytes. "main" changes whenever the author updates the data.
REVISION = "6c21457b9ebf0a6a7f5b91e11281d65d456ea30e"
DATA_URL = (
    "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/"
    f"resolve/{REVISION}/data/train-00000-of-00001.parquet"
)


def download_data(url: str, dest: Path, force: bool = False) -> Path:
    """Download `url` to `dest`, skipping the download if `dest` already exists.

    Writes to a temporary `.part` file first, so an interrupted download
    never leaves a half-written file that looks complete.
    """
    if dest.exists() and not force:
        click.echo(
            f"Found {dest}; skipping download (use --force-download to refresh)."
        )
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    click.echo(f"Downloading {url}\n  -> {dest}")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)
    return dest


def validate_raw_data(path: Path) -> None:
    """Check the downloaded parquet file before anything else uses it."""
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


@click.command()
@click.option(
    "--url", default=DATA_URL, show_default=True, help="URL of the raw data file."
)
@click.option(
    "--raw-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/raw/steam_games.parquet"),
    show_default=True,
    help="Path to save the raw parquet file to.",
)
@click.option(
    "--force-download", is_flag=True, help="Download again even if the raw file exists."
)
def main(url, raw_file, force_download):
    """Download the raw Steam games dataset to --raw-file."""
    dest = download_data(url, raw_file, force=force_download)
    validate_raw_data(dest)


if __name__ == "__main__":
    main()
