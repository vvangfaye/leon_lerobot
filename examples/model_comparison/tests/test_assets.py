from __future__ import annotations

import hashlib

import pytest
from comparison.assets import download_file


class Response:
    status_code = 200

    def __init__(self, data: bytes):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, _):
        yield self.data


def test_mirror_download_requires_verified_content(tmp_path, monkeypatch):
    contents = b"expected model bytes"
    digest = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr("comparison.assets.requests.get", lambda *args, **kwargs: Response(contents))
    result = download_file(tmp_path, "model.bin", digest)
    assert result["sha256"] == digest
    assert (tmp_path / "model.bin").read_bytes() == contents
    assert not (tmp_path / "model.bin.partial").exists()
    with pytest.raises(ValueError, match="failed checksum"):
        download_file(tmp_path, "bad.bin", "0" * 64)
    assert not (tmp_path / "bad.bin").exists()


def test_mirror_download_does_not_overwrite_unrelated_file(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"keep this")
    with pytest.raises(ValueError, match="Existing asset"):
        download_file(tmp_path, "model.bin", "0" * 64)
    assert path.read_bytes() == b"keep this"


def test_mirror_download_resumes_at_exact_byte_offset(tmp_path, monkeypatch):
    contents = b"abcdefgh"
    (tmp_path / "model.bin.partial").write_bytes(contents[:4])
    response = Response(contents[4:])
    response.status_code = 206
    response.headers = {"Content-Range": "bytes 4-7/8"}

    def get(*args, **kwargs):
        assert kwargs["headers"]["Range"].startswith("bytes=4-")
        return response

    monkeypatch.setattr("comparison.assets.requests.get", get)
    download_file(tmp_path, "model.bin", hashlib.sha256(contents).hexdigest())
    assert (tmp_path / "model.bin").read_bytes() == contents


def test_mirror_rejects_a_misaligned_range(tmp_path, monkeypatch):
    response = Response(b"abcd")
    response.status_code = 206
    response.headers = {"Content-Range": "bytes 4-7/8"}
    monkeypatch.setattr("comparison.assets.requests.get", lambda *args, **kwargs: response)
    with pytest.raises(ValueError, match="incorrect byte range"):
        download_file(tmp_path, "model.bin", hashlib.sha256(b"abcd").hexdigest())
