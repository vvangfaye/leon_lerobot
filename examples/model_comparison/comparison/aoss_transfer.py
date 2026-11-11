"""HTTPS multipart transfer with short-lived signatures from the existing SCO host."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import select
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

SIGNER = r"""
import datetime, hashlib, hmac, json, subprocess, sys, urllib.parse
configuration = json.loads(sys.stdin.readline())
host, prefix = configuration['host'], configuration['prefix']
def read_setting(name):
    result = subprocess.run(['/home/faye/.local/bin/sco', 'config', 'get', name],
                            capture_output=True, text=True, timeout=10, check=True)
    return result.stdout.strip()
access = read_setting('core.access_key_id')
secret = read_setting('core.access_key_secret')
for line in sys.stdin:
    try:
        request = json.loads(line)
        key = request['key']
        if not key.startswith(prefix) or '..' in key.split('/'):
            raise ValueError('Object outside the migration prefix')
        if request['method'] not in ['GET', 'PUT', 'POST', 'HEAD', 'DELETE']:
            raise ValueError('Unsupported object operation')
        now = datetime.datetime.now(datetime.timezone.utc)
        stamp, day = now.strftime('%Y%m%dT%H%M%SZ'), now.strftime('%Y%m%d')
        scope = day + '/cn-sh-01/s3/aws4_request'
        params = dict(request.get('query', {}))
        params.update({'X-Amz-Algorithm':'AWS4-HMAC-SHA256',
                       'X-Amz-Credential':access+'/'+scope, 'X-Amz-Date':stamp,
                       'X-Amz-Expires':'3600', 'X-Amz-SignedHeaders':'host'})
        query = urllib.parse.urlencode(sorted(params.items()), quote_via=urllib.parse.quote, safe='~')
        uri = '/' + urllib.parse.quote(key, safe='/-_.~')
        canonical = request['method']+'\n'+uri+'\n'+query+'\nhost:'+host+'\n\nhost\nUNSIGNED-PAYLOAD'
        to_sign = 'AWS4-HMAC-SHA256\n'+stamp+'\n'+scope+'\n'+hashlib.sha256(canonical.encode()).hexdigest()
        signing_key = ('AWS4'+secret).encode()
        for part in [day, 'cn-sh-01', 's3', 'aws4_request']:
            signing_key = hmac.new(signing_key, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(signing_key, to_sign.encode(), hashlib.sha256).hexdigest()
        print(json.dumps({'url':'https://'+host+uri+'?'+query+'&X-Amz-Signature='+signature}), flush=True)
    except Exception:
        print(json.dumps({'error':'Object signing failed; private details suppressed'}), flush=True)
"""


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def xml_value(content: bytes, key: str) -> str:
    root = ET.fromstring(content)
    return next(node.text or "" for node in root.iter() if node.tag.rsplit("}", 1)[-1] == key)


class AossClient:
    def __init__(self, host: str, prefix: str, ssh_host: str = "slai-jiang2-local") -> None:
        self.host, self.prefix = host, prefix
        self.lock = threading.Lock()
        # The process arguments contain executable code, never an access key or a signed URL.
        import shlex

        self.process = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=8",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                ssh_host,
                "python3 -u -c " + shlex.quote(SIGNER),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"host": host, "prefix": prefix}) + "\n")
        self.process.stdin.flush()

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)

    def signed_url(self, method: str, key: str, query: dict[str, str] | None = None) -> str:
        with self.lock:
            assert self.process.stdin is not None and self.process.stdout is not None
            self.process.stdin.write(json.dumps({"method": method, "key": key, "query": query or {}}) + "\n")
            self.process.stdin.flush()
            if not select.select([self.process.stdout], [], [], 30)[0]:
                raise RuntimeError("AOSS signer timed out")
            response = json.loads(self.process.stdout.readline())
            if "url" not in response:
                raise RuntimeError("AOSS signer rejected the request")
            return response["url"]

    def request(
        self, method: str, key: str, query: dict[str, str] | None = None, **kwargs: Any
    ) -> requests.Response:
        url = self.signed_url(method, key, query)
        for attempt in range(3):
            try:
                response = requests.request(
                    method,
                    url,
                    timeout=(15, 180),
                    allow_redirects=False,
                    **kwargs,
                )
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError(f"AOSS {method} network failure; private URL suppressed") from None
                time.sleep(1 + attempt)
                continue
            if response.status_code < 500 and response.status_code != 429:
                return response
            if attempt < 2:
                response.close()
                time.sleep(1 + attempt)
        raise RuntimeError(f"AOSS {method} failed after bounded retries")

    def require(self, response: requests.Response, expected: tuple[int, ...]) -> None:
        if response.status_code not in expected:
            try:
                code = xml_value(response.content, "Code")
            except (ET.ParseError, StopIteration):
                code = "unknown"
            raise RuntimeError(f"AOSS HTTP {response.status_code}: {code}")

    def upload(
        self,
        source: Path,
        key: str,
        state_path: Path,
        *,
        workers: int = 4,
        part_size: int = 64 * 2**20,
        progress: Any = None,
    ) -> dict[str, Any]:
        """Resume the exact same immutable source, with server ETag checks for every part."""
        with source.open("rb") as stream:
            descriptor = stream.fileno()
            info = os.fstat(descriptor)
            identity = {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns, "inode": info.st_ino}
            state: dict[str, Any]
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if (
                    state["key"] != key
                    or state["source_identity"] != identity
                    or state["part_size"] != part_size
                ):
                    raise ValueError("Multipart resume source or part size changed")
                if state.get("complete"):
                    response = self.request("HEAD", key)
                    self.require(response, (200,))
                    if int(response.headers["Content-Length"]) != info.st_size:
                        raise ValueError("Completed object size changed")
                    return state
            else:
                response = self.request("POST", key, {"uploads": ""})
                self.require(response, (200,))
                state = {
                    "key": key,
                    "source": str(source),
                    "source_identity": identity,
                    "part_size": part_size,
                    "upload_id": xml_value(response.content, "UploadId"),
                    "parts": {},
                    "complete": False,
                    "started_at": time.time(),
                }
                write_json(state_path, state)

            upload_id = state["upload_id"]
            part_count = (info.st_size + part_size - 1) // part_size
            digests: dict[int, bytes] = {}
            sha = hashlib.sha256()
            # Read the descriptor throughout: pruning a checkpoint path cannot switch its contents.
            for number in range(1, part_count + 1):
                payload = os.pread(descriptor, part_size, (number - 1) * part_size)
                sha.update(payload)
                digests[number] = hashlib.md5(payload, usedforsecurity=False).digest()
            state["sha256"] = sha.hexdigest()
            write_json(state_path, state)

            def upload_part(number: int) -> tuple[int, str]:
                payload = os.pread(descriptor, part_size, (number - 1) * part_size)
                if not payload:
                    raise ValueError("Source changed or an invalid multipart range was requested")
                response = self.request(
                    "PUT", key, {"partNumber": str(number), "uploadId": upload_id}, data=payload
                )
                self.require(response, (200,))
                etag = response.headers.get("ETag", "").strip('"')
                if etag.lower() != digests[number].hex():
                    raise ValueError("AOSS part checksum did not match the local source")
                return number, etag

            remaining = [n for n in range(1, part_count + 1) if str(n) not in state["parts"]]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(upload_part, n) for n in remaining]
                for future in concurrent.futures.as_completed(futures):
                    number, etag = future.result()
                    state["parts"][str(number)] = etag
                    state["uploaded_bytes"] = sum(
                        min(part_size, info.st_size - (int(n) - 1) * part_size) for n in state["parts"]
                    )
                    state["updated_at"] = time.time()
                    write_json(state_path, state)
                    if progress is not None:
                        progress(state)
            after = os.fstat(descriptor)
            if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                raise ValueError("Source was modified during upload")
            complete = ET.Element("CompleteMultipartUpload")
            for number in range(1, part_count + 1):
                part = ET.SubElement(complete, "Part")
                ET.SubElement(part, "PartNumber").text = str(number)
                ET.SubElement(part, "ETag").text = '"' + state["parts"][str(number)] + '"'
            response = self.request("POST", key, {"uploadId": upload_id}, data=ET.tostring(complete))
            self.require(response, (200,))
            expected = (
                hashlib.md5(
                    b"".join(digests[n] for n in range(1, part_count + 1)), usedforsecurity=False
                ).hexdigest()
                + f"-{part_count}"
            )
            if xml_value(response.content, "ETag").strip('"').lower() != expected:
                raise ValueError("Completed multipart ETag did not match")
            response = self.request("HEAD", key)
            self.require(response, (200,))
            if int(response.headers["Content-Length"]) != info.st_size:
                raise ValueError("Completed object length did not match")
            state.update(complete=True, finished_at=time.time(), etag=expected)
            write_json(state_path, state)
            return state
