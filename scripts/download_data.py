"""Download the raw Steam games dataset from Hugging Face to data/raw/steam_games.parquet.

Usage (from the repository root):

    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --force-download
"""

import os
import sys
from pathlib import Path

import click

# Add the repository root to the import path, so src/ can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.download_data import download_data
from src.validate_raw_data import validate_raw_data

# Pinned to a commit SHA from the dataset's "History" tab on Hugging Face
# so every run downloads the same bytes. "main" changes whenever the author updates the data.
REVISION = "6c21457b9ebf0a6a7f5b91e11281d65d456ea30e"
DATA_URL = (
    "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/"
    f"resolve/{REVISION}/data/train-00000-of-00001.parquet"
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
    try:
        dest = download_data(url, raw_file, force=force_download)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--url")
    validate_raw_data(dest)


if __name__ == "__main__":
    main()
