
import io
import pytest
import pandas as pd
import click
from click.testing import CliRunner
from unittest.mock import Mock

from scripts import download_data as dd


# ---------------------------------------------------------------------
# Tests for download_data()
# ---------------------------------------------------------------------

def test_download_creates_file(tmp_path, monkeypatch):
    dest = tmp_path / "steam.parquet"

    monkeypatch.setattr(
        dd.urllib.request,
        "urlopen",
        lambda url: io.BytesIO(b"test data"),
    )

    result = dd.download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"test data"


def test_download_skips_existing_file(tmp_path, monkeypatch):
    dest = tmp_path / "steam.parquet"
    dest.write_bytes(b"existing data")

    def unexpected_download(url):
        raise AssertionError("Download should not be called")

    monkeypatch.setattr(dd.urllib.request, "urlopen", unexpected_download)

    result = dd.download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"existing data"


def test_download_force_replaces_file(tmp_path, monkeypatch):
    dest = tmp_path / "steam.parquet"
    dest.write_bytes(b"old data")

    monkeypatch.setattr(
        dd.urllib.request,
        "urlopen",
        lambda url: io.BytesIO(b"new data"),
    )

    dd.download_data("https://example.com/data.parquet", dest, force=True)

    assert dest.read_bytes() == b"new data"


def test_download_raises_error_on_failed_download(tmp_path, monkeypatch):
    dest = tmp_path / "steam.parquet"

    def fail_download(url):
        raise OSError("Network error")

    monkeypatch.setattr(dd.urllib.request, "urlopen", fail_download)

    with pytest.raises(OSError, match="Network error"):
        dd.download_data("https://example.com/data.parquet", dest)

    assert not dest.exists()


# ---------------------------------------------------------------------
# Tests for validate_raw_data()
# ---------------------------------------------------------------------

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
def write_parquet(tmp_path):
    def _write(df):
        path = tmp_path / "steam.parquet"
        df.to_parquet(path)
        return path
    return _write


def test_validate_accepts_valid_data_with_nan(write_parquet):
    df = make_valid_dataframe()
    df.loc[0, "price"] = float("nan")

    dd.validate_raw_data(write_parquet(df))


def test_validate_rejects_unreadable_file(tmp_path):
    path = tmp_path / "bad.parquet"
    path.write_text("not parquet")

    with pytest.raises(click.ClickException, match="not a readable parquet file"):
        dd.validate_raw_data(path)


def test_validate_rejects_missing_column_or_null_id(write_parquet):
    invalid_data = [
        make_valid_dataframe().drop(columns=["genres"]),
        make_valid_dataframe().assign(appID=[None, 2]),
    ]

    for df in invalid_data:
        with pytest.raises(click.ClickException, match="failed validation"):
            dd.validate_raw_data(write_parquet(df))


def test_validate_rejects_negative_values(write_parquet):
    for col in ["price", "positive", "negative"]:
        df = make_valid_dataframe()
        df[col] = [-1, 5]

        with pytest.raises(click.ClickException, match="failed validation"):
            dd.validate_raw_data(write_parquet(df))



# ---------------------------------------------------------------------
# Tests for main()
# ---------------------------------------------------------------------

def test_main_downloads_and_validates(tmp_path, monkeypatch):
    dest = tmp_path / "steam_games.parquet"
    download_mock = Mock(return_value=dest)
    validate_mock = Mock()

    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    runner = CliRunner()
    result = runner.invoke(dd.main, ["--raw-file", str(dest)])

    assert result.exit_code == 0
    download_mock.assert_called_once_with(dd.DATA_URL, dest, force=False)
    validate_mock.assert_called_once_with(dest)


def test_main_accepts_custom_url_and_path(tmp_path, monkeypatch):
    dest = tmp_path / "custom.parquet"
    download_mock = Mock(return_value=dest)
    validate_mock = Mock()

    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    runner = CliRunner()
    result = runner.invoke(
        dd.main,
        ["--url", "https://example.com/custom.parquet", "--raw-file", str(dest)],
    )

    assert result.exit_code == 0
    download_mock.assert_called_once_with(
        "https://example.com/custom.parquet", dest, force=False
    )
    validate_mock.assert_called_once_with(dest)


def test_main_passes_force_download(tmp_path, monkeypatch):
    dest = tmp_path / "steam_games.parquet"
    download_mock = Mock(return_value=dest)
    validate_mock = Mock()

    monkeypatch.setattr(dd, "download_data", download_mock)
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    runner = CliRunner()
    result = runner.invoke(
        dd.main, ["--raw-file", str(dest), "--force-download"]
    )

    assert result.exit_code == 0
    download_mock.assert_called_once_with(dd.DATA_URL, dest, force=True)
    validate_mock.assert_called_once_with(dest)


def test_main_exits_when_download_fails(tmp_path, monkeypatch):
    def fail_download(url, dest, force=False):
        raise click.ClickException("Download failed")

    monkeypatch.setattr(dd, "download_data", fail_download)

    validate_mock = Mock()
    monkeypatch.setattr(dd, "validate_raw_data", validate_mock)

    runner = CliRunner()
    result = runner.invoke(
        dd.main, ["--raw-file", str(tmp_path / "steam_games.parquet")]
    )

    assert result.exit_code != 0
    validate_mock.assert_not_called()
