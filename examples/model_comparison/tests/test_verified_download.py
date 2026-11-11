import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from comparison.verified_download import download_verified


@pytest.fixture
def range_server():
    content = bytes(range(256)) * 4096
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"])
            start, end = map(int, match.groups())
            requests.append((start, end))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(content[start : end + 1])

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/checkpoint", content, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_verified_download_resumes_valid_blocks_and_repairs_corrupt_cached_block(tmp_path, range_server):
    url, data, requests = range_server
    block = 128 * 1024
    target = tmp_path / "final.ckpt"
    partial = target.with_suffix(".ckpt.partial")
    partial.write_bytes(data[:block] + b"x" * block + bytes(len(data) - 2 * block))
    digest = hashlib.sha256(data).hexdigest()
    target.with_suffix(".ckpt.download.json").write_text(
        json.dumps(
            {
                "bytes": len(data),
                "sha256": digest,
                "block_size": block,
                "done": {
                    str(i): hashlib.sha256(data[i * block : (i + 1) * block]).hexdigest() for i in range(2)
                },
            }
        )
    )
    result = download_verified(url, target, len(data), digest, block_size=block, reserve_bytes=0, workers=3)
    assert result["verified"] and target.read_bytes() == data
    assert not partial.exists()
    assert (0, block - 1) not in requests
    assert (block, 2 * block - 1) in requests
    assert len(requests) == len(data) // block - 1


def test_failed_whole_file_hash_is_never_published(tmp_path, range_server):
    url, data, _ = range_server
    target = tmp_path / "final.ckpt"
    with pytest.raises(ValueError, match="SHA-256"):
        download_verified(url, target, len(data), "0" * 64, block_size=256 * 1024, reserve_bytes=0)
    assert not target.exists()
    assert target.with_suffix(".ckpt.partial").exists()
