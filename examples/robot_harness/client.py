"""HTTP client for the existing inference platform; never opens robot hardware."""

from __future__ import annotations

from urllib.parse import urlparse

import requests


class HarnessClient:
    def __init__(self, url: str = "http://127.0.0.1:7862") -> None:
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Use the loopback inference platform (or a local SSH tunnel)")
        self.url = url.rstrip("/")
        self.http = requests.Session()
        self.http.trust_env = False

    def request(self, path: str, data: dict | None = None) -> dict:
        response = self.http.request(
            "GET" if data is None else "POST",
            self.url + path,
            json=data,
            headers={"X-Platform-Request": "1"},
            timeout=10,
        )
        result = response.json()
        if not response.ok:
            raise ValueError(result.get("error", f"HTTP {response.status_code}"))
        return result

    def status(self) -> dict:
        return self.request("/api/harness")

    def observation(self) -> dict:
        return self.request("/api/harness/observation")

    def frame(self, path: str) -> bytes:
        if not path.startswith("/api/harness/frame?"):
            raise ValueError("Unexpected frame URL")
        response = self.http.get(self.url + path, timeout=5)
        if not response.ok:
            raise ValueError("Observation changed; fetch the current observation again")
        return response.content

    def start(
        self,
        task_id: str,
        mode: str = "agent",
        duration: float = 180,
        record: bool = False,
        executor: str = "vla",
    ) -> dict:
        status = self.status()
        program = status["catalog"].get("code_program")
        return self.request(
            "/api/harness/start",
            {
                "revision": status["inference"]["revision"],
                "task_id": task_id,
                "options": {"mode": mode},
                "duration": duration,
                "record": record,
                "executor": executor,
                **({"program_sha256": program["sha256"]} if executor == "code" and program else {}),
            },
        )

    def submit(self, decision: dict) -> dict:
        return self.request("/api/harness/decision", decision)

    def stop(self, run_id: str) -> dict:
        return self.request("/api/harness/stop", {"run_id": run_id})
