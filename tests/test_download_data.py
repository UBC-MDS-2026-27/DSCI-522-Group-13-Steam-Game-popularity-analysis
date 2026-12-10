import io
from pathlib import Path
from unittest.mock import Mock

import click
from click.testing import CliRunner
import pandas as pd
import pytest

from scripts import download_data as dd


class FakeStream:
    """Stand-in for urllib response so tests do not hit the network."""

    def __init__(self, content: bytes):
        self._buffer = io.BytesIO(content)

    def read(self, *args, **kwargs):
        return self._buffer.read(*args, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def make_valid_dataframe():
    return pd.DataFrame({
        "appID": [1, 2],
        "name": ["Game A", "Game B"],
        "release_date": ["2020-01-01", "2021-01-01"],
        "price": [10.0, 20.0],
        "supported_languages": ["English", "English"],
        "categories": ["Action", "Adventure"],
        "genres": ["Action", "Adventure"],
        "positive": [100, 200],
        "negative": [10, 20],
    })


@pytest.fixture
def serve_download(monkeypatch):
    def _serve(content: bytes):
        monkeypatch.setattr(
            dd.urllib.request,
            "urlopen",
            lambda url: FakeStream(content),
        )

    return _serve


@pytest.fixture
def write_parquet(tmp_path):
    def _write(df):
        path = tmp_path / "steam.parquet"
        df.to_parquet(path)
        return path

    return _write


# ---------- download_data ----------

# Normal cases


def test_download_creates_file(serve_download, tmp_path):
    serve_download(b"test data")
    dest = tmp_path / "steam.parquet"

    result = dd.download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"test data"
    assert not dest.with_name(dest.name + ".part").exists()


def test_download_skips_existing_file(monkeypatch, tmp_path):
    dest = tmp_path / "steam.parquet"
    dest.write_bytes(b"existing data")

    def unexpected_download(url):
        raise AssertionError("Download should not be called")

    monkeypatch.setattr(dd.urllib.request, "urlopen", unexpected_download)

    result = dd.download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"existing data"


# Edge case


def test_download_creates_missing_parent_folder(serve_download, tmp_path):
    serve_download(b"data")
    dest = tmp_path / "new" / "folder" / "steam.parquet"

    dd.download_data("https://example.com/data.parquet", dest)

    assert dest.read_bytes() == b"data"


# Error


def test_download_raises_error_on_failed_download(monkeypatch, tmp_path):
    dest = tmp_path / "steam.parquet"

    def fail_download(url):
        raise OSError("Network error")

    monkeypatch.setattr(dd.urllib.request, "urlopen", fail_download)

    with pytest.raises(OSError, match="Network error"):
        dd.download_data("https://example.com/data.parquet", dest)

    assert not dest.exists()


# ---------- validate_raw_data ----------

# Normal cases


def test_validate_accepts_clean_data(write_parquet):
    dd.validate_raw_data(write_parquet(make_valid_dataframe()))


def test_validate_accepts_extra_columns(write_parquet):
    df = make_valid_dataframe().assign(developer=["X", "Y"])

    dd.validate_raw_data(write_parquet(df))


# Edge case (NaN is allowed, and 0 is the boundary of ">= 0")


def test_validate_accepts_nan_and_zero_values(write_parquet):
    df = make_valid_dataframe()
    df.loc[0, "price"] = float("nan")
    df["positive"] = 0

    dd.validate_raw_data(write_parquet(df))


# Error


def test_validate_rejects_missing_column(write_parquet):
    df = make_valid_dataframe().drop(columns=["genres"])

    with pytest.raises(click.ClickException, match="failed validation"):
        dd.validate_raw_data(write_parquet(df))


# ---------- main ----------

# Normal cases


def test_main_downloads_and_validates(monkeypatch, tmp_path):
    dest = tmp_path / "steam_games.parquet"
    download_mock = Mock(return_value=dest)
    validate_mock = Mock()
    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    result = CliRunner().invoke(dd.main, ["--raw-file", str(dest)])

    assert result.exit_code == 0
    download_mock.assert_called_once_with(dd.DATA_URL, dest, force=False)
    validate_mock.assert_called_once_with(dest)


def test_main_accepts_custom_url_and_path(monkeypatch, tmp_path):
    dest = tmp_path / "custom.parquet"
    download_mock = Mock(return_value=dest)
    validate_mock = Mock()
    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    result = CliRunner().invoke(
        dd.main,
        ["--url", "https://example.com/custom.parquet", "--raw-file", str(dest)],
    )

    assert result.exit_code == 0
    download_mock.assert_called_once_with(
        "https://example.com/custom.parquet", dest, force=False
    )
    validate_mock.assert_called_once_with(dest)


# Edge case


def test_main_uses_default_raw_file(monkeypatch):
    default = Path("data/raw/steam_games.parquet")
    download_mock = Mock(return_value=default)
    validate_mock = Mock()
    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    result = CliRunner().invoke(dd.main, [])

    assert result.exit_code == 0
    download_mock.assert_called_once_with(dd.DATA_URL, default, force=False)
    validate_mock.assert_called_once_with(default)


# Error


def test_main_exits_when_download_fails(monkeypatch, tmp_path):
    def fail_download(url, dest, force=False):
        raise click.ClickException("Download failed")

    validate_mock = Mock()
    monkeypatch.setattr(dd, "download_data", fail_download)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    result = CliRunner().invoke(
        dd.main, ["--raw-file", str(tmp_path / "steam_games.parquet")]
    )

    assert result.exit_code != 0
    assert "Download failed" in result.output
    validate_mock.assert_not_called()
    