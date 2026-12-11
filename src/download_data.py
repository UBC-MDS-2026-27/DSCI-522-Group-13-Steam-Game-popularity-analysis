import shutil
import urllib.request
from pathlib import Path

import click


def download_data(url: str, dest: Path, force: bool = False) -> Path:
    """Download `url` to `dest`, skipping the download if `dest` already exists.

    Writes to a temporary `.part` file first, so an interrupted download
    never leaves a half-written file that looks complete.

    Parameters
    ----------
    url : str
        Address of the file to download. Must start with http:// or https://.
    dest : pathlib.Path
        Where to save the file. Missing parent folders are created.
    force : bool, default False
        Download again even if `dest` already exists.

    Returns
    -------
    pathlib.Path
        `dest`, the path of the downloaded (or already present) file.

    Raises
    ------
    ValueError
        If `url` is not an http:// or https:// address.
    OSError
        If the download itself fails (for example, no network).

    Examples
    --------
    >>> download_data(DATA_URL, Path("data/raw/steam_games.parquet"))
    """
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError(f"url must be an http:// or https:// address, got {url!r}")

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
