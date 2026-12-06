"""AI API client for the in-app chat: supporting both Anthropic (Claude) and Google (Gemini).

The chat is the API mode of the AI panel; the preferred mode is Claude Code driving the app over MCP, which needs no
key here.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Protocol


DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_MODEL = DEFAULT_ANTHROPIC_MODEL

DEFAULT_ANTHROPIC_MODELS: list[dict[str, str]] = [
    {"id": "claude-opus-5-5", "label": "Claude Opus 5.5"},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
    {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5"},
]

DEFAULT_GEMINI_MODELS: list[dict[str, str]] = [
    {"id": "gemini-3-flash-preview", "label": "Gemini 3 Flash Preview (Recommended, Free Tier)"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon"},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen"},
    {"id": "gemini-4-argon", "label": "Gemini 4 Argon"},
    {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash"},
    {"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash"},
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash"},
]

DEFAULT_AGY_MODELS: list[dict[str, str]] = [
    {"id": "", "label": "Antigravity Default (Subscription)"},
    {"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"},
    {"id": "gemini-4-neon-xhigh", "label": "Gemini 4 Neon (XHigh)"},
    {"id": "gemini-4-neon-medium", "label": "Gemini 4 Neon (Medium)"},
    {"id": "gemini-4-neon-low", "label": "Gemini 4 Neon (Low)"},
    {"id": "gemini-4-carbon-high", "label": "Gemini 4 Carbon (High)"},
    {"id": "gemini-4-carbon-medium", "label": "Gemini 4 Carbon (Medium)"},
    {"id": "gemini-4-carbon-low", "label": "Gemini 4 Carbon (Low)"},
    {"id": "gemini-4-hydrogen-xhigh", "label": "Gemini 4 Hydrogen (XHigh)"},
    {"id": "gemini-4-hydrogen-high", "label": "Gemini 4 Hydrogen (High)"},
    {"id": "gemini-4-hydrogen-medium", "label": "Gemini 4 Hydrogen (Medium)"},
    {"id": "gemini-4-hydrogen-low", "label": "Gemini 4 Hydrogen (Low)"},
    {"id": "gemini-pro-orchestrator-neon", "label": "Orchestrator (Neon)"},
    {"id": "gemini-pro-orchestrator", "label": "Orchestrator (Carbon)"},
    {"id": "gemini-pro-orchestrator-argon", "label": "Orchestrator (Argon)"},
    {"id": "claude-opus-5-5-high", "label": "Claude Opus 5.5 (High)"},
    {"id": "claude-opus-5-5-medium", "label": "Claude Opus 5.5 (Medium)"},
    {"id": "claude-opus-5-5-low", "label": "Claude Opus 5.5 (Low)"},
    {"id": "claude-sonnet-5-5-high", "label": "Claude Sonnet 5.5 (High)"},
    {"id": "claude-sonnet-5-5-medium", "label": "Claude Sonnet 5.5 (Medium)"},
    {"id": "claude-sonnet-5-5-low", "label": "Claude Sonnet 5.5 (Low)"},
]
AGY_MODEL_IDS = {m["id"] for m in DEFAULT_AGY_MODELS if m["id"]}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_GEMINI_SKIP_SUBSTRINGS = (
    "-tts", "-image", "nano-banana", "omni", "transcribe",
    "robotics", "computer-use", "embedding", "-live", "decision",
    "customtools", "-latest", "flash-lite",
)
_MODELS_LOCK = threading.Lock()
_AGY_MODELS_CACHE: tuple[float, list[dict[str, str]]] | None = None
_GEMINI_MODELS_CACHE: tuple[float, list[dict[str, str]]] | None = None
_ANTHROPIC_MODELS_CACHE: tuple[float, list[dict[str, str]]] | None = None
_MODELS_TTL = 300.0  # seconds (also refreshed proactively at startup)
_GEMINI_MODELS_TTL = _MODELS_TTL
_MODELS_REFRESHING = False
_MODELS_REFRESHED_AT: float | None = None

GEMINI_MODEL_ALIASES = {
    "gemini-4": "gemini-4-argon",
    "gemini-4.0": "gemini-4-argon",
    "gemini-4-pro": "gemini-4-argon",
    "4": "gemini-4-argon",
    "4.0": "gemini-4-argon",
}


class MessagesClient(Protocol):
    """The slice of anthropic.Anthropic().messages the loop uses (tests pass a scripted fake)."""

    def create(self, **kwargs: Any) -> Any: ...


ENV_FILE = Path(__file__).resolve().parents[3] / ".env"  # backend/.env


def _read_env_file(env: Path) -> None:
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.strip().partition("=")
        k = k.removeprefix("export ").strip()
        if sep and k in ENV_KEYS and k not in _SHELL_ENV:
            os.environ[k] = v.strip().strip('"').strip("'")


def load_env_key(env: Path = ENV_FILE) -> None:
    """Read API keys and configuration from backend/.env (and desktop data_root/.env) unless the shell set them.

    Called before every AI request, so a key added to the file works without restarting the backend.
    """
    _read_env_file(env)
    if env == ENV_FILE and os.environ.get("PRINT_ASSIST_DESKTOP") == "1":
        from ..project import data_root

        _read_env_file(data_root() / ".env")


ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "PRINT_ASSIST_AI_PROVIDER",
    "PRINT_ASSIST_MODEL",
    "ANTHROPIC_WORKSPACE_ID",
)
_SHELL_ENV = {k for k in ENV_KEYS if os.environ.get(k)}


def find_agy_bin() -> str | None:
    """Locate the Antigravity CLI (`agy`) binary if installed."""
    explicit = os.environ.get("AGY_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("agy")
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / "agy",
        Path("/opt/homebrew/bin/agy"),
        Path("/usr/local/bin/agy"),
    ]
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        candidates = [
            Path.home() / ".local" / "bin" / "agy.exe",
            Path.home() / ".local" / "bin" / "agy.cmd",
            local_app / "Programs" / "Antigravity" / "bin" / "agy.exe",
            local_app / "Programs" / "Antigravity" / "bin" / "agy.cmd",
        ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


class AgyClient:
    """Marker client that executes turns via the Antigravity CLI (`agy -p`)."""

    def __init__(self, binary: str) -> None:
        self.binary = binary


def provider(override: str | None = None) -> str:
    """Return active provider: 'agy', 'gemini', or 'anthropic'.

    Can be explicitly set with override or PRINT_ASSIST_AI_PROVIDER ('agy', 'gemini', or 'anthropic').
    Otherwise auto-detects based on available API keys and model name, defaulting
    to 'anthropic' for backwards compatibility.
    """
    load_env_key()
    p = (override or os.environ.get("PRINT_ASSIST_AI_PROVIDER") or "").strip().lower()
    if p in ("agy", "antigravity"):
        return "agy"
    if p in ("gemini", "google"):
        return "gemini"
    if p in ("anthropic", "claude"):
        return "anthropic"

    model = (os.environ.get("PRINT_ASSIST_MODEL") or "").lower()
    if model.startswith("gemini") or model in GEMINI_MODEL_ALIASES:
        return "gemini"

    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if has_gemini and not has_anthropic:
        return "gemini"
    if has_anthropic and not has_gemini:
        return "anthropic"

    return "anthropic"


def model_name(model_override: str | None = None, provider_override: str | None = None) -> str:
    load_env_key()
    p = provider_override or provider()
    if p == "agy":
        m = (model_override or "").strip()
        if not m:
            return ""
        known = list_agy_models(force_refresh=False, non_blocking=True)
        for item in known:
            if item["id"] == m:
                return item["id"]
        # Map legacy display names saved in older projects (e.g. "Gemini 4 Hydrogen (High)") to their canonical slug
        low = m.lower()
        for item in known:
            if item["id"] and item["label"].lower() == low:
                return item["id"]
        # Accept any explicitly selected non-empty Antigravity model ID (so brand-new CLI models always work)
        return m
    custom = (model_override or os.environ.get("PRINT_ASSIST_MODEL") or "").strip()
    if custom:
        if p == "gemini":
            return GEMINI_MODEL_ALIASES.get(custom.lower(), custom)
        return custom
    return DEFAULT_GEMINI_MODEL if p == "gemini" else DEFAULT_ANTHROPIC_MODEL


def has_api_key(provider_override: str | None = None) -> bool:
    load_env_key()
    p = provider_override or provider()
    if p == "agy":
        return bool(find_agy_bin())
    if p == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY"))
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def make_anthropic_client() -> MessagesClient:
    load_env_key()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("No Anthropic API key: set ANTHROPIC_API_KEY in your shell or in backend/.env, then restart the backend")
    import anthropic

    # An organisation-level key (not scoped to a workspace) must name the workspace to bill on every request.
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    # The beta namespace: the chat sends the server-side refusal fallback (see chat.py).
    return anthropic.Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None).beta.messages


def make_gemini_client() -> Any:
    load_env_key()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("No Gemini API key: set GEMINI_API_KEY in your shell or in backend/.env, then restart the backend")
    from google import genai

    client = genai.Client(api_key=key, http_options={"timeout": 180000})
    try:
        from google.genai._gaos.utils import RetryConfig

        if hasattr(client, "interactions") and hasattr(client.interactions, "sdk_configuration"):
            # Disable automatic long backoff sleeps on 429 so errors report immediately to the UI
            client.interactions.sdk_configuration.retry_config = RetryConfig("none", None, False)
    except Exception:
        pass
    return client


def make_agy_client() -> AgyClient:
    binary = find_agy_bin()
    if not binary:
        raise RuntimeError("Antigravity CLI (`agy`) not found; install `agy` or set AGY_BIN")
    return AgyClient(binary)


def make_client(provider_override: str | None = None) -> Any:
    load_env_key()
    p = provider_override or provider()
    if p == "agy":
        return make_agy_client()
    if p == "gemini":
        return make_gemini_client()
    return make_anthropic_client()


def _parse_agy_models_output(raw: str) -> list[dict[str, str]]:
    """Parse `agy models` stdout (`<slug>\\t<Display Name>` or 2+-space columns) into dropdown entries."""
    cleaned = _ANSI_RE.sub("", raw or "")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in cleaned.splitlines():
        s = line.strip()
        if not s or "fetching available models" in s.lower():
            continue
        if "\t" in s:
            mid, _, label = s.partition("\t")
            mid, label = mid.strip(), label.strip()
        else:
            parts = re.split(r"\s{2,}", s, maxsplit=1)
            mid = parts[0].strip()
            label = parts[1].strip() if len(parts) > 1 else mid
        if not mid or mid in seen or " " in mid:
            continue
        seen.add(mid)
        out.append({"id": mid, "label": label or mid})
    return out


def list_agy_models(force_refresh: bool = False, *, non_blocking: bool = False) -> list[dict[str, str]]:
    """Fetch available Antigravity CLI models via `agy models`, caching briefly for fast UI status polls."""
    global _AGY_MODELS_CACHE
    now = time.time()
    with _MODELS_LOCK:
        if not force_refresh and _AGY_MODELS_CACHE is not None:
            cached_at, cached_models = _AGY_MODELS_CACHE
            if non_blocking or (now - cached_at < _MODELS_TTL):
                return list(cached_models)
        if non_blocking:
            return list(DEFAULT_AGY_MODELS)

    binary = find_agy_bin()
    if not binary:
        return list(DEFAULT_AGY_MODELS)

    try:
        run_kw: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": 12,
        }
        if sys.platform == "win32":
            run_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run([binary, "models"], **run_kw)
        if res.returncode == 0 and res.stdout:
            parsed = _parse_agy_models_output(res.stdout)
            if parsed:
                result = [{"id": "", "label": "Antigravity Default (Subscription)"}, *parsed]
                with _MODELS_LOCK:
                    _AGY_MODELS_CACHE = (now, result)
                    AGY_MODEL_IDS.update(m["id"] for m in parsed if m["id"])
                return list(result)
    except Exception:
        pass

    with _MODELS_LOCK:
        if _AGY_MODELS_CACHE is not None:
            return list(_AGY_MODELS_CACHE[1])
    return list(DEFAULT_AGY_MODELS)


def list_gemini_models(force_refresh: bool = False, *, non_blocking: bool = False) -> list[dict[str, str]]:
    """Fetch available Gemini chat models from the API, caching briefly for fast UI status polls."""
    global _GEMINI_MODELS_CACHE
    load_env_key()
    if not os.environ.get("GEMINI_API_KEY"):
        return list(DEFAULT_GEMINI_MODELS)

    now = time.time()
    with _MODELS_LOCK:
        if not force_refresh and _GEMINI_MODELS_CACHE is not None:
            cached_at, cached_models = _GEMINI_MODELS_CACHE
            if non_blocking or (now - cached_at < _GEMINI_MODELS_TTL):
                return list(cached_models)
        if non_blocking:
            return list(DEFAULT_GEMINI_MODELS)

    try:
        client = make_gemini_client()
        fetched: list[dict[str, str]] = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            actions = getattr(m, "supported_actions", None) or []
            if not name.startswith("models/gemini-") or "generateContent" not in actions:
                continue
            mid = name.removeprefix("models/")
            if any(s in mid for s in _GEMINI_SKIP_SUBSTRINGS):
                continue
            label = getattr(m, "display_name", None) or mid
            if mid == "gemini-3-flash-preview":
                label = f"{label} (Recommended, Free Tier)"
            fetched.append({"id": mid, "label": label})

        if fetched:
            # Put recommended model first, then newest models first
            fetched.sort(key=lambda x: (x["id"] != "gemini-3-flash-preview", x["id"]), reverse=False)
            rec = [x for x in fetched if x["id"] == "gemini-3-flash-preview"]
            others = list(reversed([x for x in fetched if x["id"] != "gemini-3-flash-preview"]))
            result = rec + others
            with _MODELS_LOCK:
                _GEMINI_MODELS_CACHE = (now, result)
            return list(result)
    except Exception:
        pass

    with _MODELS_LOCK:
        if _GEMINI_MODELS_CACHE is not None:
            return list(_GEMINI_MODELS_CACHE[1])
    return list(DEFAULT_GEMINI_MODELS)


def list_anthropic_models(force_refresh: bool = False, *, non_blocking: bool = False) -> list[dict[str, str]]:
    """Fetch available Claude chat models from the Anthropic API, caching briefly for fast UI polls."""
    global _ANTHROPIC_MODELS_CACHE
    load_env_key()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return list(DEFAULT_ANTHROPIC_MODELS)

    now = time.time()
    with _MODELS_LOCK:
        if not force_refresh and _ANTHROPIC_MODELS_CACHE is not None:
            cached_at, cached_models = _ANTHROPIC_MODELS_CACHE
            if non_blocking or (now - cached_at < _MODELS_TTL):
                return list(cached_models)
        if non_blocking:
            return list(DEFAULT_ANTHROPIC_MODELS)

    try:
        import anthropic

        ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        client = anthropic.Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
        page = client.models.list(limit=50, timeout=10.0)
        items = getattr(page, "data", page) or []
        fetched: list[dict[str, str]] = []
        seen: set[str] = set()
        for m in items:
            mid = (getattr(m, "id", "") or "").strip()
            if not mid or mid in seen or not mid.startswith("claude-"):
                continue
            seen.add(mid)
            label = (getattr(m, "display_name", None) or mid).strip()
            fetched.append({"id": mid, "label": label})
        if fetched:
            with _MODELS_LOCK:
                _ANTHROPIC_MODELS_CACHE = (now, fetched)
            return list(fetched)
    except Exception:
        pass

    with _MODELS_LOCK:
        if _ANTHROPIC_MODELS_CACHE is not None:
            return list(_ANTHROPIC_MODELS_CACHE[1])
    return list(DEFAULT_ANTHROPIC_MODELS)


def models_refresh_state() -> dict[str, Any]:
    with _MODELS_LOCK:
        return {"refreshing": _MODELS_REFRESHING, "refreshed_at": _MODELS_REFRESHED_AT}


def refresh_all_models(force_refresh: bool = True) -> dict[str, list[dict[str, str]]]:
    """Query Antigravity CLI, Gemini API, and Anthropic API concurrently for any newly released models."""
    global _MODELS_REFRESHING, _MODELS_REFRESHED_AT
    with _MODELS_LOCK:
        _MODELS_REFRESHING = True
    results: dict[str, list[dict[str, str]]] = {}
    try:
        workers = [
            threading.Thread(
                target=lambda: results.__setitem__("agy", list_agy_models(force_refresh=force_refresh)),
                name="refresh-agy-models",
                daemon=True,
            ),
            threading.Thread(
                target=lambda: results.__setitem__("gemini", list_gemini_models(force_refresh=force_refresh)),
                name="refresh-gemini-models",
                daemon=True,
            ),
            threading.Thread(
                target=lambda: results.__setitem__("anthropic", list_anthropic_models(force_refresh=force_refresh)),
                name="refresh-anthropic-models",
                daemon=True,
            ),
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=14.0)
        return {
            "agy": results.get("agy") or list_agy_models(non_blocking=True),
            "gemini": results.get("gemini") or list_gemini_models(non_blocking=True),
            "anthropic": results.get("anthropic") or list_anthropic_models(non_blocking=True),
        }
    finally:
        with _MODELS_LOCK:
            _MODELS_REFRESHING = False
            _MODELS_REFRESHED_AT = time.time()


def refresh_all_models_async() -> None:
    """Kick off non-blocking model discovery in the background (called at app startup)."""
    with _MODELS_LOCK:
        if _MODELS_REFRESHING:
            return
    t = threading.Thread(target=refresh_all_models, kwargs={"force_refresh": True}, name="startup-models-check", daemon=True)
    t.start()

