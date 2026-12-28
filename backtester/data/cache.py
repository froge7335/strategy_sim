from __future__ import annotations

import io
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path

import httpx
import pandas as pd

RETRY_WAITS = (1, 2, 4)
FILE_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)


class Cache:
    def __init__(self, root: Path = Path(".cache")) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.parquet"

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def read(self, key: str) -> pd.DataFrame | None:
        try:
            # All at once, so the file is only open for a moment.
            content = _when_free(self._path(key).read_bytes)
        except FileNotFoundError:
            return None
        return pd.read_parquet(io.BytesIO(content))

    def write(self, key: str, data: pd.DataFrame) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A unique name, so parallel downloads of the same key can't clash.
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            data.to_parquet(temporary, index=False, compression="zstd")
            _when_free(lambda: os.replace(temporary, path))
        except PermissionError:
            # Another program keeps the older copy open. That one is good too.
            if not path.exists():
                raise
        finally:
            temporary.unlink(missing_ok=True)


def _when_free[Result](use: Callable[[], Result]) -> Result:
    """Windows refuses to open or replace a file for the moment another thread or process is using it."""
    for wait in FILE_WAITS:
        try:
            return use()
        except PermissionError:
            time.sleep(wait)
    return use()


class DownloadError(RuntimeError):
    def __init__(self, url: str, problem: str, status: int | None = None) -> None:
        super().__init__(f"Download failed: {url}\n{problem}")
        self.status = status


class Downloader:
    """HTTP GET for one host, with its rate limit and retries. Safe to share between threads."""

    def __init__(
        self, per_minute: int, transport: httpx.BaseTransport | None = None, headers: dict | None = None, burst: int | None = None
    ) -> None:
        self.per_minute = per_minute
        self.burst = burst  # most requests in any 10 seconds
        try:
            # These headers can hold a key, and a redirect would send it to another host.
            self._client = httpx.Client(timeout=60, follow_redirects=headers is None, headers=headers, transport=transport)
        except UnicodeEncodeError:
            raise ValueError("A request header has characters that can't be sent.") from None
        self._sent: deque[float] = deque()
        self._lock = threading.Lock()

    def get(self, url: str, params: dict | None = None, headers: dict | None = None) -> httpx.Response | None:
        """Return the response, or None if the file doesn't exist."""
        for wait in (*RETRY_WAITS, None):
            self._wait_for_turn()
            response = None
            try:
                response = self._client.get(url, params=params, headers=headers)
            except httpx.LocalProtocolError:
                # The error's own text can show a header, and so a key.
                raise DownloadError(url, "The request couldn't be sent, because it isn't valid.") from None
            except httpx.TransportError as error:
                problem = f"{type(error).__name__}: {error}"
            else:
                if response.status_code == 404:
                    return None
                if response.is_success:
                    return response
                problem = f"HTTP {response.status_code}: {response.text[:200]}"
                if response.status_code != 429 and response.status_code < 500:
                    break
            if wait is not None:
                time.sleep(max(wait, _retry_after(response)))
        raise DownloadError(str(httpx.URL(url, params=params)), problem, response.status_code if response is not None else None)

    def _wait_for_turn(self) -> None:
        with self._lock:
            if len(self._sent) == self.per_minute:
                time.sleep(max(0.0, self._sent.popleft() + 60 - time.monotonic()))
            if self.burst and len(self._sent) >= self.burst:
                time.sleep(max(0.0, self._sent[-self.burst] + 10 - time.monotonic()))
            self._sent.append(time.monotonic())


def _retry_after(response: httpx.Response | None) -> int:
    value = response.headers.get("retry-after", "") if response is not None else ""
    return min(int(value), 60) if value.isdigit() else 0
