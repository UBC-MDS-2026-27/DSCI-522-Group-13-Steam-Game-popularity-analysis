"""Download the raw Steam games dataset from Hugging Face to data/raw/steam_games.parquet.

Usage (from the repository root):

    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --force-download
"""

import shutil
import urllib.request
from pathlib import Path

import click

# Pinned to a commit SHA from the dataset's "History" tab on Hugging Face
# so every run downloads the same bytes. "main" changes whenever the author updates the data.
REVISION = "6c21457b9ebf0a6a7f5b91e11281d65d456ea30e"
DATA_URL = (
    "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/"
    f"resolve/{REVISION}/data/train-00000-of-00001.parquet"
)
RAW_FILENAME = "steam_games.parquet"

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

@click.command()
@click.option("--url", default=DATA_URL, show_default=True, help="URL of the raw data file.")
@click.option(
    "--raw-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("data/raw"),
    show_default=True,
    help="Directory to save the raw data in.",
)
@click.option("--force-download", is_flag=True, help="Download again even if the raw file exists.")
def main(url, raw_dir, force_download):
    """Download the raw Steam games dataset to --raw-dir."""
    download_data(url, raw_dir / RAW_FILENAME, force=force_download)


if __name__ == "__main__":
    main()