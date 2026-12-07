"""Strict HTTP client for the WP01 minibinder lab service."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from .contracts import nonblank


class LabClientError(RuntimeError):
    """Structured error from the WP01 lab HTTP endpoint."""

    def __init__(self, message: str, *, status_code: int | None = None, transient: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.transient = transient


def resolve_lab_url(target: str | Path) -> str:
    text = str(target).strip()
    if text.startswith(("http://", "https://")):
        return text.rstrip("/")
    endpoints_path = Path(text).resolve() / "endpoints.json"
    data = json.loads(endpoints_path.read_text(encoding="utf-8"))
    return nonblank(data.get("lab_url"), "lab_url").rstrip("/")


class LabClient:
    """Talks exclusively to WP01 HTTP endpoints without direct filesystem or SQLite access."""

    def __init__(self, lab_url: str, *, token: str | None = None, timeout: float = 10.0,
                 expected_backend: str | None = None):
        self.lab_url = nonblank(lab_url, "lab_url").rstrip("/")
        self.token = token
        self.timeout = timeout
        self.expected_backend = expected_backend
        self._opener = build_opener(ProxyHandler({}))

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.expected_backend:
            headers["X-Minibinder-Expected-Backend"] = self.expected_backend
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        req = Request(self.lab_url + path, data=data, headers=self._headers(json_body=data is not None), method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw_body = resp.read()
            return json.loads(raw_body.decode("utf-8"))
        except HTTPError as exc:
            with exc:
                try:
                    raw = exc.read().decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    raw = ""
            try:
                detail = json.loads(raw).get("error", raw)
            except ValueError:
                detail = raw or str(exc)
            transient = exc.code in (429,) or exc.code >= 500
            raise LabClientError(str(detail), status_code=exc.code, transient=transient) from exc
        except (URLError, OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LabClientError(str(exc), status_code=None, transient=True) from exc

    def info(self) -> dict:
        return self._request("GET", "/v1/info")

    def list_requests(self, campaign_id: str, *, round_number: int | None = None, pending_only: bool = True) -> list[dict]:
        params: dict[str, str] = {"campaign_id": nonblank(campaign_id, "campaign_id")}
        if round_number is not None:
            params["round"] = str(round_number)
        if not pending_only:
            params["pending_only"] = "false"
        return self._request("GET", "/v1/lab-requests?" + urlencode(params))["items"]

    def validate_receipt(self, receipt: dict) -> dict:
        return self._request("POST", "/v1/lab-results:validate", receipt)

    def submit_receipt(self, receipt: dict) -> dict:
        return self._request("POST", "/v1/lab-results", receipt)
