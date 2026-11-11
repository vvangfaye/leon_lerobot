"""Bounded NumPy transport for isolated model servers; never deserializes pickle."""

from __future__ import annotations

import io
import socket
import struct
import threading
import zipfile
from collections.abc import Callable
from contextlib import suppress

import numpy as np

from .contracts import Prediction

MAX_BYTES = 64 * 1024 * 1024


def _read(sock: socket.socket, count: int) -> bytes:
    output = bytearray()
    while len(output) < count:
        block = sock.recv(count - len(output))
        if not block:
            raise ConnectionError("Model connection closed before the complete response")
        output.extend(block)
    return bytes(output)


def receive(sock: socket.socket) -> dict:
    size = struct.unpack("!I", _read(sock, 4))[0]
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Model message exceeds the size limit")
    payload = _read(sock, size)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
            raise ValueError("Uncompressed model message exceeds the size limit")
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def send(sock: socket.socket, payload: dict) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    value = buffer.getvalue()
    if len(value) > MAX_BYTES:
        raise ValueError("Model message exceeds the size limit")
    sock.sendall(struct.pack("!I", len(value)) + value)


def exchange(port: int, payload: dict, timeout: float = 120) -> dict:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        send(sock, payload)
        result = receive(sock)
    if "error" in result:
        raise RuntimeError(str(result["error"]))
    return result


def request(port: int, payload: dict, timeout: float = 120) -> Prediction:
    result = exchange(port, payload, timeout)
    return Prediction(result["actions"], str(result["space"]), float(result["seconds"]), str(result["model"]))


def serve(
    predict: Callable[[dict], Prediction],
    port: int,
    stop: threading.Event | None = None,
    *,
    metadata: dict | None = None,
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(4)
        server.settimeout(0.25)
        print(f"Model ready on 127.0.0.1:{port}", flush=True)
        while stop is None or not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            with connection:
                connection.settimeout(120)
                try:
                    payload = receive(connection)
                    if str(payload.get("op", "predict")) == "health":
                        send(connection, {"ready": True, **(metadata or {})})
                        continue
                    result = predict(payload)
                    send(
                        connection,
                        {
                            "actions": result.actions,
                            "space": result.space,
                            "seconds": result.seconds,
                            "model": result.model,
                        },
                    )
                except Exception as error:
                    # A disconnected client must not stop the model server.
                    with suppress(OSError):
                        send(connection, {"error": f"{type(error).__name__}: {error}"})
