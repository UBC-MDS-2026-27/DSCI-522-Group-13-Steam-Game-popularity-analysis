import io
import urllib.request

import pytest

from src.download_data import download_data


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


@pytest.fixture
def serve_download(monkeypatch):
    def _serve(content: bytes):
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda url: FakeStream(content),
        )

    return _serve


### FUNCTION:
### Tests for download_data()

# Normal cases


def test_download_creates_file(serve_download, tmp_path):
    serve_download(b"test data")
    dest = tmp_path / "steam.parquet"

    result = download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"test data"
    assert not dest.with_name(dest.name + ".part").exists()


def test_download_skips_existing_file(monkeypatch, tmp_path):
    dest = tmp_path / "steam.parquet"
    dest.write_bytes(b"existing data")

    def unexpected_download(url):
        raise AssertionError("Download should not be called")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_download)

    result = download_data("https://example.com/data.parquet", dest)

    assert result == dest
    assert dest.read_bytes() == b"existing data"


# Edge case


def test_download_creates_missing_parent_folder(serve_download, tmp_path):
    serve_download(b"data")
    dest = tmp_path / "new" / "folder" / "steam.parquet"

    download_data("https://example.com/data.parquet", dest)

    assert dest.read_bytes() == b"data"


# Error


# error: wrong input, url is not an http(s) address
def test_download_rejects_bad_url(monkeypatch, tmp_path):
    def unexpected_download(url):
        raise AssertionError("Download should not be called")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_download)

    with pytest.raises(ValueError, match="http"):
        download_data("not a url", tmp_path / "steam.parquet")


def test_download_raises_error_on_failed_download(monkeypatch, tmp_path):
    dest = tmp_path / "steam.parquet"

    def fail_download(url):
        raise OSError("Network error")

    monkeypatch.setattr(urllib.request, "urlopen", fail_download)

    with pytest.raises(OSError, match="Network error"):
        download_data("https://example.com/data.parquet", dest)

    assert not dest.exists()
