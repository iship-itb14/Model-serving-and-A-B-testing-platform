"""Object storage for model files and metadata.

On GCP the root is ``gs://<bucket>/<prefix>``; for local development it is ``file:///some/dir``
(a Docker volume shared between the management API and serving containers).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse


class ObjectStore(Protocol):
    def put_bytes(self, uri: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def get_bytes(self, uri: str) -> bytes: ...
    def exists(self, uri: str) -> bool: ...


def join_uri(root: str, *parts: str) -> str:
    root = root.rstrip("/")
    return "/".join([root, *(p.strip("/") for p in parts)])


class LocalStore:
    """``file://`` URIs. Writes are atomic (temp file + rename) so readers never see partial files."""

    @staticmethod
    def _path(uri: str) -> Path:
        parsed = urlparse(uri)
        if parsed.scheme != "file":
            raise ValueError(f"LocalStore cannot handle {uri!r}")
        return Path(parsed.path)

    def put_bytes(self, uri: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        path = self._path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get_bytes(self, uri: str) -> bytes:
        return self._path(uri).read_bytes()

    def exists(self, uri: str) -> bool:
        return self._path(uri).exists()


class GCSStore:
    """``gs://`` URIs via google-cloud-storage (uses Workload Identity on GKE)."""

    def __init__(self) -> None:
        from google.cloud import storage  # imported lazily: only GCP deployments need it

        self._client = storage.Client()

    @staticmethod
    def _split(uri: str) -> tuple[str, str]:
        parsed = urlparse(uri)
        if parsed.scheme != "gs" or not parsed.netloc:
            raise ValueError(f"GCSStore cannot handle {uri!r}")
        return parsed.netloc, parsed.path.lstrip("/")

    def put_bytes(self, uri: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        bucket, key = self._split(uri)
        self._client.bucket(bucket).blob(key).upload_from_string(data, content_type=content_type)

    def get_bytes(self, uri: str) -> bytes:
        bucket, key = self._split(uri)
        return self._client.bucket(bucket).blob(key).download_as_bytes()

    def exists(self, uri: str) -> bool:
        bucket, key = self._split(uri)
        return self._client.bucket(bucket).blob(key).exists()


_stores: dict[str, ObjectStore] = {}


def store_for(uri: str) -> ObjectStore:
    scheme = urlparse(uri).scheme
    if scheme not in _stores:
        if scheme == "file":
            _stores[scheme] = LocalStore()
        elif scheme == "gs":
            _stores[scheme] = GCSStore()
        else:
            raise ValueError(f"unsupported storage scheme in {uri!r} (use gs:// or file://)")
    return _stores[scheme]
