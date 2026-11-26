"""The MCP server's only way out: HTTP to the Audiogram engine on loopback.

Every request goes through ``Engine``, which
  - refuses an engine address that is not a loopback host (127.0.0.0/8, ::1,
    localhost), never follows redirects and ignores proxy settings;
  - allows only the routes the editing tools need, by method and exact path
    shape (no DELETE, no /api/files*, no /api/config, no uploads, no paid
    automated correction);
  - checks project ids, job ids and picture filenames before they reach a
    URL, so no argument can turn into another route.
"""
from __future__ import annotations

import ipaddress
import re
import uuid
from typing import Any
from urllib.parse import SplitResult, quote, urlsplit

import httpx
from mcp.server.mcpserver.exceptions import ToolError

DEFAULT_API = "http://127.0.0.1:5000"

_FILENAME = re.compile(r"[A-Za-z0-9._-]+")
_JOB_ID = re.compile(r"[0-9a-f]{8}")

_PID = r"[0-9a-fA-F-]{36}"
_FILE = r"[A-Za-z0-9._-]+"
_JID = r"[0-9a-f]{8}"
# (method, path pattern): everything else is refused before any request.
ALLOWED_ROUTES = tuple((method, re.compile(pattern)) for method, pattern in (
    ("GET", r"/api/projects"),
    ("GET", rf"/api/projects/{_PID}"),
    ("GET", rf"/api/projects/{_PID}/transcript"),
    ("GET", rf"/api/projects/{_PID}/transcript/history"),
    ("GET", rf"/api/projects/{_PID}/post-text"),
    ("GET", rf"/api/projects/{_PID}/broll"),
    ("GET", rf"/api/projects/{_PID}/broll/{_FILE}"),
    ("GET", rf"/api/projects/{_PID}/picture-roles"),
    ("GET", rf"/api/projects/{_PID}/frame"),
    ("GET", rf"/api/projects/{_PID}/thumbnail/quotes"),
    ("GET", r"/api/broll/pool"),
    ("GET", r"/api/broll/pool/catalog"),
    ("POST", r"/api/broll/pool/catalog/drafts"),
    ("GET", r"/api/broll/pool/roles"),
    ("GET", rf"/api/broll/pool/{_FILE}"),
    ("GET", r"/api/bookends"),
    ("GET", rf"/api/jobs/{_JID}"),
    ("PATCH", rf"/api/projects/{_PID}"),
    ("POST", rf"/api/projects/{_PID}/broll/transfer"),
    ("POST", rf"/api/projects/{_PID}/correct/manual-edit"),
    ("POST", rf"/api/projects/{_PID}/transcript/restore"),
    ("POST", rf"/api/projects/{_PID}/preview"),
    ("POST", rf"/api/projects/{_PID}/render"),
    ("POST", rf"/api/projects/{_PID}/thumbnail/proof"),
))
# The project settings the tools may change.
PATCHABLE_SETTINGS = frozenset({
    "intro_title", "outro_title", "intro_kicker", "outro_kicker", "scenes", "image_roles",
})


class EngineError(ToolError):
    """The engine refused or could not be reached; the message is for Claude
    (a ToolError, so one that escapes a tool reaches Claude as it is)."""

    def __init__(self, message: str, status: int | None = None, details: Any = None):
        super().__init__(message)
        self.status = status
        self.details = details


def _check_origin(parts: SplitResult, url: str) -> str:
    """The origin's host name, or ValueError unless it is a bare http(s) origin."""
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"AUDIOGRAM_API must be an http address on this computer, got {url!r}")
    if parts.username or parts.password or parts.query or parts.fragment or parts.path not in ("", "/"):
        raise ValueError("AUDIOGRAM_API must be just the engine's address, such as http://127.0.0.1:5000")
    return parts.hostname


def _loopback_host(host: str) -> str:
    """``host`` as the URL names it, or ValueError unless it is loopback."""
    if host.lower() == "localhost":
        host = "127.0.0.1"
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(f"AUDIOGRAM_API must name a loopback address, not {host!r}") from None
        if not address.is_loopback:
            raise ValueError(f"AUDIOGRAM_API must be on this computer (loopback), not {host!r}")
    if ":" in host:
        host = f"[{host}]"
    return host


def loopback_base(url: str) -> str:
    """The engine's base URL, or ValueError unless it is a plain loopback
    http(s) origin. ``localhost`` is pinned to 127.0.0.1 so a hosts file
    cannot point it elsewhere."""
    parts = urlsplit((url or "").strip())
    host = _loopback_host(_check_origin(parts, url))
    port = parts.port
    return f"{parts.scheme}://{host}" + (f":{port}" if port else "")


def project_path(project_id: str, suffix: str = "") -> str:
    """``/api/projects/<id><suffix>`` for a well-formed project id."""
    try:
        canonical = str(uuid.UUID(str(project_id)))
    except (ValueError, TypeError, AttributeError):
        raise EngineError(f"{project_id!r} is not a project id; list_projects shows them.") from None
    return f"/api/projects/{canonical}{suffix}"


def check_filename(name: str) -> str:
    """A picture filename as the engine allows it (letters, digits, . _ -)."""
    if not isinstance(name, str) or not _FILENAME.fullmatch(name) or name in (".", ".."):
        raise EngineError(f"{name!r} is not a picture filename (letters, digits, '.', '_' and '-' only).")
    return name


def check_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise EngineError(f"{job_id!r} is not a job id (8 lowercase hex characters).")
    return job_id


def _route_allowed(method: str, path: str) -> bool:
    return any(method == allowed and pattern.fullmatch(path) for allowed, pattern in ALLOWED_ROUTES)


def _check_patch(json: Any) -> None:
    """Refuse a PATCH body that changes anything but the patchable settings."""
    settings = (json or {}).get("settings") if isinstance(json, dict) else None
    if set(json or {}) != {"settings"} or not isinstance(settings, dict) \
            or not set(settings) <= PATCHABLE_SETTINGS:
        raise EngineError("The Audiogram tools may only change titles, the storyboard and picture roles.")


def _refusal(response: httpx.Response) -> EngineError:
    """The error for an engine answer of 400 or more (its own message when it gave one)."""
    message, details = f"HTTP {response.status_code}", None
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        message = str(body.get("error") or message)
        details = body.get("details")
    return EngineError(message, response.status_code, details)


class Engine:
    """A small synchronous client for the engine (the MCP SDK runs sync tools
    in worker threads; httpx.Client is safe to share between them)."""

    def __init__(self, base_url: str = DEFAULT_API, *, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = loopback_base(base_url)
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False,
                                  follow_redirects=False, transport=transport,
                                  headers={"User-Agent": "audiogram-mcp"})

    def close(self) -> None:
        self._http.close()

    def url(self, path: str) -> str:
        """An address the owner can open (for example a rendered sample)."""
        return self.base_url + path

    # ---- requests -------------------------------------------------------

    def _request(self, method: str, path: str, *, params: Any = None, json: Any = None,
                 timeout: float | None = None) -> httpx.Response:
        if not _route_allowed(method, path):
            raise EngineError(f"The Audiogram tools may not call {method} {path}.")
        if method == "PATCH":
            _check_patch(json)
        response = self._send(method, path, params=params, json=json, timeout=timeout)
        if response.status_code >= 400:
            raise _refusal(response)
        return response

    def _send(self, method: str, path: str, *, params: Any, json: Any, timeout: float | None) -> httpx.Response:
        try:
            return self._http.request(method, path, params=params, json=json,
                                      timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT)
        except httpx.TimeoutException:
            raise EngineError("Audiogram Studio took too long to answer. Try again in a moment.") from None
        except httpx.TransportError:
            raise EngineError(
                f"Audiogram Studio is not running at {self.base_url}. "
                "Ask the owner to open the app, then try again.") from None

    def get(self, path: str, params: Any = None, *, timeout: float | None = None) -> Any:
        return self._request("GET", path, params=params, timeout=timeout).json()

    def get_bytes(self, path: str, params: Any = None, *, timeout: float | None = None) -> tuple[bytes, httpx.Headers]:
        response = self._request("GET", path, params=params, timeout=timeout)
        return response.content, response.headers

    def post(self, path: str, body: dict[str, Any], *, timeout: float | None = None) -> Any:
        return self._request("POST", path, json=body, timeout=timeout).json()

    def post_bytes(self, path: str, body: dict[str, Any], *, timeout: float | None = None) -> tuple[bytes, httpx.Headers]:
        response = self._request("POST", path, json=body, timeout=timeout)
        return response.content, response.headers

    def patch_settings(self, project_id: str, settings: dict[str, Any]) -> Any:
        return self._request("PATCH", project_path(project_id), json={"settings": settings}).json()

    # ---- conveniences ---------------------------------------------------

    def picture_url(self, filename: str, project_id: str | None = None) -> str:
        name = quote(check_filename(filename), safe="")
        if project_id:
            return project_path(project_id, f"/broll/{name}")
        return f"/api/broll/pool/{name}"
