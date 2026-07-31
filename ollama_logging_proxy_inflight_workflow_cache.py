import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

# =============================================================================
# Configuration
# =============================================================================

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

APP_BRAND_NAME = os.getenv("OLLAMA_PROXY_BRAND_NAME", "Ollama Proxy")
APP_VERSION = os.getenv("OLLAMA_PROXY_VERSION", "0.1.0")
APP_GITHUB_URL = os.getenv(
    "OLLAMA_PROXY_GITHUB_URL",
    "https://github.com/your-org/ollama-proxy",
)

LOG_DIR = Path(os.getenv("OLLAMA_LOG_DIR", "./logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

READABLE_LOG_FILE = LOG_DIR / "ollama_readable.log"

CACHE_DB = Path(
    os.getenv(
        "OLLAMA_PROXY_CACHE_DB",
        str(LOG_DIR / "ollama_response_cache.sqlite3"),
    )
)

HISTORY_DB = Path(
    os.getenv(
        "OLLAMA_PROXY_HISTORY_DB",
        str(LOG_DIR / "ollama_request_history.sqlite3"),
    )
)

HISTORY_ENABLED = os.getenv("OLLAMA_PROXY_HISTORY_ENABLED", "1") == "1"

# Cache modes:
# - off        : no cache
# - read_write : read cache and store misses
# - read_only  : read cache only
# - refresh    : bypass old cache, call upstream, overwrite cache
CACHE_MODE = os.getenv("OLLAMA_PROXY_CACHE_MODE", "off").strip().lower()

CACHE_ENABLED_PATH_PREFIXES = tuple(
    prefix.strip()
    for prefix in os.getenv(
        "OLLAMA_PROXY_CACHE_PATH_PREFIXES",
        "/api/chat,/api/generate,/v1/chat/completions,/v1/completions",
    ).split(",")
    if prefix.strip()
)

CACHE_ONLY_SUCCESS = os.getenv("OLLAMA_PROXY_CACHE_ONLY_SUCCESS", "1") == "1"
CACHE_KEY_VERSION = os.getenv("OLLAMA_PROXY_CACHE_KEY_VERSION", "v1")

# If enabled, cache validation treats strong JSON-only prompt instructions as JSON mode
# even when the client did not send OpenAI response_format or Ollama format="json".
CACHE_VALIDATE_JSON_PROMPTS = (
    os.getenv("OLLAMA_PROXY_CACHE_VALIDATE_JSON_PROMPTS", "1") == "1"
)

# Cache key strategy:
# - exact    : hash the complete HTTP request body, current behavior.
# - workflow : use a stable workflow-level cache key when supplied; fallback to exact
#              if no workflow key is provided so the proxy remains safe by default.
# - hybrid   : use workflow key when supplied, otherwise exact request body key.
CACHE_KEY_STRATEGY = os.getenv(
    "OLLAMA_PROXY_CACHE_KEY_STRATEGY",
    "exact",
).strip().lower()

WORKFLOW_CACHE_KEY_HEADER = os.getenv(
    "OLLAMA_PROXY_WORKFLOW_CACHE_KEY_HEADER",
    "x-ollama-proxy-workflow-cache-key",
).strip().lower()

PROJECT_HEADER = os.getenv(
    "OLLAMA_PROXY_PROJECT_HEADER",
    "x-ollama-proxy-project",
).strip().lower()

PROFILE_HEADER = os.getenv(
    "OLLAMA_PROXY_PROFILE_HEADER",
    "x-ollama-proxy-profile",
).strip().lower()

WORKFLOW_HEADER = os.getenv(
    "OLLAMA_PROXY_WORKFLOW_HEADER",
    "x-ollama-proxy-workflow",
).strip().lower()

TRACE_ID_HEADER = os.getenv(
    "OLLAMA_PROXY_TRACE_ID_HEADER",
    "x-ollama-proxy-trace-id",
).strip().lower()

STEP_HEADER = os.getenv(
    "OLLAMA_PROXY_STEP_HEADER",
    "x-ollama-proxy-step",
).strip().lower()

# Deduplicate concurrent identical cacheable requests inside this proxy process.
# This prevents parallel workflow runs from sending the same cache-miss request
# to Ollama multiple times while the first request is still running.
INFLIGHT_DEDUP_ENABLED = os.getenv("OLLAMA_PROXY_INFLIGHT_DEDUP", "1") == "1"

# Logging body truncation to avoid giant logs.
LOG_BODY_MAX_CHARS = int(os.getenv("OLLAMA_PROXY_LOG_BODY_MAX_CHARS", "200000"))

# Bypass embeddings completely: no cache, no readable log.
BYPASS_EMBEDDING_CALLS = os.getenv("OLLAMA_PROXY_BYPASS_EMBEDDINGS", "1") == "1"

EMBEDDING_PATH_PREFIXES = tuple(
    prefix.strip()
    for prefix in os.getenv(
        "OLLAMA_PROXY_EMBEDDING_PATH_PREFIXES",
        "/api/embeddings,/api/embed,/v1/embeddings",
    ).split(",")
    if prefix.strip()
)

EMBEDDING_MODEL_PATTERNS = tuple(
    pattern.strip().lower()
    for pattern in os.getenv(
        "OLLAMA_PROXY_EMBEDDING_MODEL_PATTERNS",
        "embed,embedding,bge,nomic-embed,mxbai-embed,e5,snowflake-arctic-embed",
    ).split(",")
    if pattern.strip()
)

TIMEOUT = httpx.Timeout(
    connect=float(os.getenv("OLLAMA_PROXY_CONNECT_TIMEOUT", "10")),
    read=float(os.getenv("OLLAMA_PROXY_READ_TIMEOUT", "300")),
    write=float(os.getenv("OLLAMA_PROXY_WRITE_TIMEOUT", "60")),
    pool=float(os.getenv("OLLAMA_PROXY_POOL_TIMEOUT", "10")),
)

ROUTING_CONFIG_PATH = os.getenv("OLLAMA_PROXY_ROUTING_CONFIG", "").strip()
ROUTING_CONFIG_JSON = os.getenv("OLLAMA_PROXY_ROUTING_CONFIG_JSON", "").strip()

app = FastAPI(title="Ollama Readable Logging Proxy With Response Cache")
logger = logging.getLogger(__name__)

log_lock = asyncio.Lock()
cache_lock = asyncio.Lock()
history_lock = asyncio.Lock()
inflight_lock = asyncio.Lock()
inflight_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
active_call_lock = asyncio.Lock()
active_proxy_calls: dict[str, dict[str, Any]] = {}


# =============================================================================
# Generic Helpers
# =============================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_parse_json(raw: bytes) -> Any:
    if not raw:
        return None

    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return raw.decode("utf-8", errors="replace")


def pretty_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            sort_keys=False,
            default=str,
        )
    except Exception:
        return str(value)


def stable_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def maybe_truncate_text(value: str, max_chars: int = LOG_BODY_MAX_CHARS) -> str:
    if len(value) <= max_chars:
        return value

    omitted = len(value) - max_chars
    return value[:max_chars] + f"\n\n... TRUNCATED {omitted} CHARACTERS ..."


def truncate_for_log(value: Any) -> Any:
    if isinstance(value, str):
        return maybe_truncate_text(value)

    if isinstance(value, list):
        return [truncate_for_log(item) for item in value]

    if isinstance(value, dict):
        return {key: truncate_for_log(item) for key, item in value.items()}

    return value


async def register_active_call(
    *,
    request_id: str,
    method: str,
    path: str,
    model: str | None,
    workflow: dict[str, Any],
) -> None:
    async with active_call_lock:
        active_proxy_calls[request_id] = {
            "request_id": request_id,
            "method": method,
            "path": path,
            "model": model,
            "workflow": workflow,
            "started_at": now_iso(),
            "started_monotonic": time.monotonic(),
        }


async def unregister_active_call(request_id: str) -> None:
    async with active_call_lock:
        active_proxy_calls.pop(request_id, None)


async def active_call_snapshot() -> dict[str, Any]:
    async with active_call_lock:
        now = time.monotonic()
        calls = []

        for item in active_proxy_calls.values():
            calls.append(
                {
                    "request_id": item["request_id"],
                    "method": item["method"],
                    "path": item["path"],
                    "model": item["model"],
                    "workflow": item["workflow"],
                    "started_at": item["started_at"],
                    "elapsed_ms": round((now - item["started_monotonic"]) * 1000, 2),
                }
            )

    calls.sort(key=lambda item: item["elapsed_ms"], reverse=True)
    return {
        "count": len(calls),
        "calls": calls[:10],
    }


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    redacted = dict(headers)

    sensitive_headers = {
        "authorization",
        "cookie",
        "x-api-key",
        "proxy-authorization",
    }

    for key in list(redacted.keys()):
        if key.lower() in sensitive_headers:
            redacted[key] = "***REDACTED***"

    return redacted


def filter_upstream_request_headers(headers: dict[str, str]) -> dict[str, str]:
    blocked = {
        "host",
        "content-length",
        "connection",
        WORKFLOW_CACHE_KEY_HEADER,
        PROJECT_HEADER,
        PROFILE_HEADER,
        WORKFLOW_HEADER,
        TRACE_ID_HEADER,
        STEP_HEADER,
    }

    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in blocked
    }


def build_target_url(base_url: str, path: str) -> str:
    split = urlsplit(base_url.rstrip("/"))
    base_path = split.path.rstrip("/")
    request_path = f"/{path.lstrip('/')}"

    if base_path and base_path != "/":
        if request_path == base_path:
            request_path = "/"
        elif request_path.startswith(f"{base_path}/"):
            request_path = request_path[len(base_path) :]

    joined_path = f"{base_path}{request_path}"
    if not joined_path.startswith("/"):
        joined_path = f"/{joined_path}"

    return urlunsplit((split.scheme, split.netloc, joined_path, "", ""))


def filter_downstream_response_headers(headers: dict[str, str]) -> dict[str, str]:
    blocked = {
        "content-encoding",
        "transfer-encoding",
        "connection",
        "content-length",
    }

    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in blocked
    }


# =============================================================================
# Workflow Cache-Key Helpers
# =============================================================================

def get_header_case_insensitive(
    headers: dict[str, str],
    name: str,
) -> str | None:
    wanted = name.lower()

    for key, value in headers.items():
        if key.lower() == wanted:
            return value

    return None


def get_workflow_cache_key(
    *,
    request_headers: dict[str, str],
    request_body: Any,
) -> str | None:
    """Read a stable workflow-level cache key from header or request body.

    Preferred input is the HTTP header configured by
    OLLAMA_PROXY_WORKFLOW_CACHE_KEY_HEADER.

    Body fallback is useful when a caller cannot set headers:
      {
        "proxy_cache": {
          "workflow_cache_key": "..."
        }
      }

    The proxy_cache block is stripped before forwarding to Ollama.
    """

    header_value = get_header_case_insensitive(
        request_headers,
        WORKFLOW_CACHE_KEY_HEADER,
    )

    if header_value and header_value.strip():
        return header_value.strip()

    if isinstance(request_body, dict):
        proxy_cache = request_body.get("proxy_cache")

        if isinstance(proxy_cache, dict):
            body_value = proxy_cache.get("workflow_cache_key")

            if body_value is not None and str(body_value).strip():
                return str(body_value).strip()

    return None


def build_upstream_body(
    *,
    raw_body: bytes,
    request_body: Any,
) -> bytes:
    """Remove proxy-only control fields before forwarding to Ollama."""

    if not isinstance(request_body, dict):
        return raw_body

    cleaned = dict(request_body)
    cleaned.pop("proxy_cache", None)

    return json.dumps(
        cleaned,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


# =============================================================================
# Embedding Bypass Helpers
# =============================================================================

def get_request_model_name(request_body: Any) -> str | None:
    if not isinstance(request_body, dict):
        return None

    model = request_body.get("model")
    if model is None:
        return None

    return str(model)


def is_embedding_path(path: str) -> bool:
    return any(path.startswith(prefix) for prefix in EMBEDDING_PATH_PREFIXES)


def is_embedding_model(model_name: str | None) -> bool:
    if not model_name:
        return False

    model_lower = model_name.lower()

    return any(pattern in model_lower for pattern in EMBEDDING_MODEL_PATTERNS)


def should_bypass_logging_and_cache_for_embeddings(
    *,
    path: str,
    request_body: Any,
) -> bool:
    if not BYPASS_EMBEDDING_CALLS:
        return False

    model_name = get_request_model_name(request_body)

    return is_embedding_path(path) or is_embedding_model(model_name)


# =============================================================================
# Routing Helpers
# =============================================================================

@dataclass(frozen=True)
class WorkflowMetadata:
    project: str | None
    profile: str | None
    workflow: str | None
    trace_id: str | None
    step: str | None


@dataclass(frozen=True)
class NormalizedRequest:
    method: str
    path: str
    requested_model: str | None
    prompt_chars: int
    json_mode: bool
    embedding: bool
    workflow_cache_key_present: bool
    request_style: str
    project: str | None
    profile: str | None
    workflow: str | None
    trace_id: str | None
    step: str | None


@dataclass(frozen=True)
class RoutingDecision:
    enabled: bool
    rule: str | None
    profile: str | None
    original_model: str | None
    selected_model: str | None
    requested_upstream: str | None
    selected_upstream: str
    selected_upstream_base_url: str
    reasons: list[str]
    applied: bool


def load_routing_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        "enabled": False,
        "default_model": None,
        "rules": [],
        "profiles": {},
        "upstreams": {
            "default": {
                "base_url": OLLAMA_BASE_URL,
            }
        },
    }

    loaded: dict[str, Any] | None = None

    if ROUTING_CONFIG_JSON:
        try:
            parsed = json.loads(ROUTING_CONFIG_JSON)
            if isinstance(parsed, dict):
                loaded = parsed
            else:
                return {
                    **config,
                    "load_error": "invalid_OLLAMA_PROXY_ROUTING_CONFIG_JSON",
                }
        except Exception:
            return {
                **config,
                "load_error": "invalid_OLLAMA_PROXY_ROUTING_CONFIG_JSON",
            }
    elif ROUTING_CONFIG_PATH:
        try:
            parsed = json.loads(Path(ROUTING_CONFIG_PATH).read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                loaded = parsed
            else:
                return {
                    **config,
                    "load_error": "routing_config_invalid_json:ValueError",
                    "config_path": ROUTING_CONFIG_PATH,
                }
        except FileNotFoundError:
            return {
                **config,
                "load_error": "routing_config_file_not_found",
                "config_path": ROUTING_CONFIG_PATH,
            }
        except Exception as exc:
            return {
                **config,
                "load_error": f"routing_config_invalid_json:{type(exc).__name__}",
                "config_path": ROUTING_CONFIG_PATH,
            }

    if loaded is None:
        return config

    merged = {**config, **loaded}

    normalized_upstreams: dict[str, dict[str, Any]] = {
        "default": {
            "base_url": OLLAMA_BASE_URL,
        }
    }

    raw_upstreams = loaded.get("upstreams")
    if isinstance(raw_upstreams, dict):
        for name, upstream_config in raw_upstreams.items():
            if not isinstance(name, str) or not isinstance(upstream_config, dict):
                continue

            base_url = upstream_config.get("base_url")
            base_url_text = str(base_url).strip() if base_url is not None else ""
            if not base_url_text:
                continue

            normalized_entry: dict[str, Any] = {
                "base_url": base_url_text.rstrip("/"),
            }

            api_key = upstream_config.get("api_key")
            if api_key is not None and str(api_key).strip():
                normalized_entry["api_key"] = str(api_key).strip()

            normalized_upstreams[name] = normalized_entry

    merged["upstreams"] = normalized_upstreams
    return merged


ROUTING_CONFIG = load_routing_config()


def routing_is_enabled() -> bool:
    return bool(ROUTING_CONFIG.get("enabled"))


def get_proxy_cache_block(request_body: Any) -> dict[str, Any]:
    if not isinstance(request_body, dict):
        return {}

    proxy_cache = request_body.get("proxy_cache")
    if not isinstance(proxy_cache, dict):
        return {}

    return proxy_cache


def get_proxy_control_value(
    *,
    request_headers: dict[str, str],
    request_body: Any,
    header_name: str,
    body_names: tuple[str, ...],
) -> str | None:
    header_value = get_header_case_insensitive(request_headers, header_name)
    if header_value and header_value.strip():
        return header_value.strip()

    proxy_cache = get_proxy_cache_block(request_body)
    for body_name in body_names:
        body_value = proxy_cache.get(body_name)
        if body_value is not None and str(body_value).strip():
            return str(body_value).strip()

    return None


def extract_workflow_metadata(
    *,
    request_headers: dict[str, str],
    request_body: Any,
) -> WorkflowMetadata:
    project = get_proxy_control_value(
        request_headers=request_headers,
        request_body=request_body,
        header_name=PROJECT_HEADER,
        body_names=("project",),
    )
    profile = get_proxy_control_value(
        request_headers=request_headers,
        request_body=request_body,
        header_name=PROFILE_HEADER,
        body_names=("profile",),
    )

    return WorkflowMetadata(
        project=project,
        profile=profile or project,
        workflow=get_proxy_control_value(
            request_headers=request_headers,
            request_body=request_body,
            header_name=WORKFLOW_HEADER,
            body_names=("workflow", "workflow_name"),
        ),
        trace_id=get_proxy_control_value(
            request_headers=request_headers,
            request_body=request_body,
            header_name=TRACE_ID_HEADER,
            body_names=("trace_id", "trace"),
        ),
        step=get_proxy_control_value(
            request_headers=request_headers,
            request_body=request_body,
            header_name=STEP_HEADER,
            body_names=("step", "workflow_step"),
        ),
    )


def estimate_prompt_chars(value: Any) -> int:
    if value is None:
        return 0

    if isinstance(value, str):
        return len(value)

    if isinstance(value, list):
        return sum(estimate_prompt_chars(item) for item in value)

    if isinstance(value, dict):
        total = 0
        for key, item in value.items():
            if key in {"messages", "prompt", "input", "content", "text"}:
                total += estimate_prompt_chars(item)
            elif key in {"proxy_cache", "options", "format", "model", "stream"}:
                continue
            else:
                total += estimate_prompt_chars(item)

        return total

    return len(str(value))


def detect_request_style(path: str, request_body: Any) -> str:
    if path.startswith("/v1/"):
        return "openai"

    if path.startswith("/api/"):
        return "ollama"

    if isinstance(request_body, dict) and "messages" in request_body:
        return "chat"

    return "unknown"


def normalize_request_metadata(
    *,
    method: str,
    path: str,
    request_body: Any,
    request_headers: dict[str, str],
) -> NormalizedRequest:
    workflow_metadata = extract_workflow_metadata(
        request_headers=request_headers,
        request_body=request_body,
    )

    return NormalizedRequest(
        method=method.upper(),
        path=path,
        requested_model=get_request_model_name(request_body),
        prompt_chars=estimate_prompt_chars(request_body),
        json_mode=request_expects_json_response(request_body),
        embedding=should_bypass_logging_and_cache_for_embeddings(
            path=path,
            request_body=request_body,
        ),
        workflow_cache_key_present=get_workflow_cache_key(
            request_headers=request_headers,
            request_body=request_body,
        ) is not None,
        request_style=detect_request_style(path, request_body),
        project=workflow_metadata.project,
        profile=workflow_metadata.profile,
        workflow=workflow_metadata.workflow,
        trace_id=workflow_metadata.trace_id,
        step=workflow_metadata.step,
    )


def _config_list(value: Any) -> list[Any]:
    if value is None:
        return []

    if isinstance(value, list):
        return value

    return [value]


def _string_matches(value: str | None, expected: Any) -> bool:
    if expected is None:
        return True

    expected_values = [str(item).lower() for item in _config_list(expected)]
    return (value or "").lower() in expected_values


def get_profile_config(profile: str | None) -> dict[str, Any]:
    if not profile:
        return {}

    profiles = ROUTING_CONFIG.get("profiles")
    if not isinstance(profiles, dict):
        return {}

    profile_config = profiles.get(profile)
    if isinstance(profile_config, dict):
        return profile_config

    return {}


def get_effective_routing_rules(profile: str | None) -> list[dict[str, Any]]:
    profile_config = get_profile_config(profile)
    rules: list[dict[str, Any]] = []

    profile_rules = profile_config.get("rules", [])
    if isinstance(profile_rules, list):
        rules.extend(rule for rule in profile_rules if isinstance(rule, dict))

    global_rules = ROUTING_CONFIG.get("rules", [])
    if isinstance(global_rules, list):
        rules.extend(rule for rule in global_rules if isinstance(rule, dict))

    return rules


def get_effective_default_model(profile: str | None) -> Any:
    profile_config = get_profile_config(profile)

    if "default_model" in profile_config:
        return profile_config.get("default_model")

    return ROUTING_CONFIG.get("default_model")


def get_routing_upstreams() -> dict[str, dict[str, Any]]:
    upstreams = ROUTING_CONFIG.get("upstreams")
    if isinstance(upstreams, dict):
        return {
            str(name): config
            for name, config in upstreams.items()
            if isinstance(name, str) and isinstance(config, dict)
        }

    return {"default": {"base_url": OLLAMA_BASE_URL}}


def get_default_upstream_base_url() -> str:
    upstreams = get_routing_upstreams()
    default_upstream = upstreams.get("default")
    if isinstance(default_upstream, dict):
        base_url = default_upstream.get("base_url")
        if base_url is not None and str(base_url).strip():
            return str(base_url).strip().rstrip("/")

    return OLLAMA_BASE_URL


def get_upstream_auth_token(upstream_name: str | None) -> str | None:
    upstreams = get_routing_upstreams()
    effective_name = (upstream_name or "default").strip() or "default"
    upstream_config = upstreams.get(effective_name) or upstreams.get("default")

    if not isinstance(upstream_config, dict):
        return None

    api_key = upstream_config.get("api_key")
    if api_key is None:
        return None

    api_key_text = str(api_key).strip()
    return api_key_text or None


def get_upstream_base_url(upstream_name: str | None) -> tuple[str, str, str | None]:
    upstreams = get_routing_upstreams()
    default_base_url = get_default_upstream_base_url()
    requested_name = (upstream_name or "default").strip() or "default"

    upstream_config = upstreams.get(requested_name)
    if not isinstance(upstream_config, dict):
        if upstream_name:
            logger.warning(
                "Unknown upstream %r referenced by routing; falling back to default upstream %s",
                upstream_name,
                default_base_url,
            )
            return "default", default_base_url, f"unknown_upstream={upstream_name}"

        return "default", default_base_url, None

    base_url = upstream_config.get("base_url")
    base_url_text = str(base_url).strip() if base_url is not None else ""
    if not base_url_text:
        if upstream_name:
            logger.warning(
                "Upstream %r has no usable base_url; falling back to default upstream %s",
                upstream_name,
                default_base_url,
            )
            return "default", default_base_url, f"invalid_upstream={upstream_name}"

        return "default", default_base_url, None

    return requested_name, base_url_text.rstrip("/"), None


def get_upstream_summaries() -> dict[str, dict[str, str]]:
    summaries: dict[str, dict[str, str]] = {}
    for name, upstream_config in get_routing_upstreams().items():
        base_url = upstream_config.get("base_url")
        if base_url is None:
            continue

        summaries[name] = {
            "base_url": str(base_url),
        }

    return summaries


def _rule_matches(
    *,
    rule: dict[str, Any],
    normalized: NormalizedRequest,
) -> tuple[bool, list[str]]:
    when = rule.get("when", {})
    if not isinstance(when, dict):
        return False, ["invalid_when"]

    reasons: list[str] = []

    if "method" in when or "methods" in when:
        expected = when.get("methods", when.get("method"))
        if not _string_matches(normalized.method, expected):
            return False, []
        reasons.append(f"method={normalized.method}")

    if "path" in when:
        expected_path = str(when["path"])
        if normalized.path != expected_path:
            return False, []
        reasons.append(f"path={expected_path}")

    if "path_prefix" in when or "path_prefixes" in when:
        prefixes = [str(item) for item in _config_list(
            when.get("path_prefixes", when.get("path_prefix"))
        )]
        matched_prefix = next(
            (prefix for prefix in prefixes if normalized.path.startswith(prefix)),
            None,
        )
        if matched_prefix is None:
            return False, []
        reasons.append(f"path_prefix={matched_prefix}")

    if "requested_model" in when or "requested_models" in when:
        expected = when.get("requested_models", when.get("requested_model"))
        if not _string_matches(normalized.requested_model, expected):
            return False, []
        reasons.append(f"requested_model={normalized.requested_model}")

    if "request_style" in when or "request_styles" in when:
        expected = when.get("request_styles", when.get("request_style"))
        if not _string_matches(normalized.request_style, expected):
            return False, []
        reasons.append(f"request_style={normalized.request_style}")

    for field_name in ("project", "profile", "workflow", "trace_id", "step"):
        plural_name = f"{field_name}s"
        if field_name not in when and plural_name not in when:
            continue

        expected = when.get(plural_name, when.get(field_name))
        actual = getattr(normalized, field_name)
        if not _string_matches(actual, expected):
            return False, []
        reasons.append(f"{field_name}={actual}")

    for field_name in ("json_mode", "embedding", "workflow_cache_key_present"):
        if field_name not in when:
            continue

        expected_bool = bool(when[field_name])
        actual_bool = bool(getattr(normalized, field_name))
        if actual_bool != expected_bool:
            return False, []
        reasons.append(f"{field_name}={actual_bool}")

    if "min_prompt_chars" in when:
        try:
            min_prompt_chars = int(when["min_prompt_chars"])
        except (TypeError, ValueError):
            return False, ["invalid_min_prompt_chars"]

        if normalized.prompt_chars < min_prompt_chars:
            return False, []
        reasons.append(f"prompt_chars>={min_prompt_chars}")

    if "max_prompt_chars" in when:
        try:
            max_prompt_chars = int(when["max_prompt_chars"])
        except (TypeError, ValueError):
            return False, ["invalid_max_prompt_chars"]

        if normalized.prompt_chars > max_prompt_chars:
            return False, []
        reasons.append(f"prompt_chars<={max_prompt_chars}")

    return True, reasons


def select_routing_decision(normalized: NormalizedRequest) -> RoutingDecision:
    default_upstream_name, default_upstream_base_url, _ = get_upstream_base_url(None)

    if not routing_is_enabled():
        return RoutingDecision(
            enabled=False,
            rule=None,
            profile=normalized.profile,
            original_model=normalized.requested_model,
            selected_model=normalized.requested_model,
            requested_upstream=None,
            selected_upstream=default_upstream_name,
            selected_upstream_base_url=default_upstream_base_url,
            reasons=[],
            applied=False,
        )

    rules = get_effective_routing_rules(normalized.profile)

    for index, rule in enumerate(rules):
        matched, reasons = _rule_matches(rule=rule, normalized=normalized)
        if not matched:
            continue

        action = rule.get("action")
        action_dict = action if isinstance(action, dict) else {}

        selected_model = rule.get("model")
        if selected_model is None:
            selected_model = action_dict.get("model")

        selected_model_str = (
            str(selected_model).strip()
            if selected_model is not None and str(selected_model).strip()
            else normalized.requested_model
        )

        requested_upstream = rule.get("upstream")
        if requested_upstream is None:
            requested_upstream = action_dict.get("upstream")

        requested_upstream_str = (
            str(requested_upstream).strip()
            if requested_upstream is not None and str(requested_upstream).strip()
            else None
        )
        selected_upstream, selected_upstream_base_url, upstream_warning = (
            get_upstream_base_url(requested_upstream_str)
        )

        rule_name = str(rule.get("name") or f"rule_{index}")
        reasons = reasons or [f"matched_rule={rule_name}"]
        if requested_upstream_str:
            reasons.append(f"requested_upstream={requested_upstream_str}")
        if upstream_warning:
            reasons.append(upstream_warning)

        return RoutingDecision(
            enabled=True,
            rule=rule_name,
            profile=normalized.profile,
            original_model=normalized.requested_model,
            selected_model=selected_model_str,
            requested_upstream=requested_upstream_str,
            selected_upstream=selected_upstream,
            selected_upstream_base_url=selected_upstream_base_url,
            reasons=reasons,
            applied=(
                selected_model_str != normalized.requested_model
                or selected_upstream_base_url != default_upstream_base_url
            ),
        )

    default_model = get_effective_default_model(normalized.profile)
    selected_default = (
        str(default_model).strip()
        if default_model is not None and str(default_model).strip()
        else normalized.requested_model
    )

    return RoutingDecision(
        enabled=True,
        rule="default" if selected_default != normalized.requested_model else None,
        profile=normalized.profile,
        original_model=normalized.requested_model,
        selected_model=selected_default,
        requested_upstream=None,
        selected_upstream=default_upstream_name,
        selected_upstream_base_url=default_upstream_base_url,
        reasons=["default_model"] if selected_default != normalized.requested_model else [],
        applied=selected_default != normalized.requested_model,
    )


def apply_routing_to_request_body(
    *,
    request_body: Any,
    decision: RoutingDecision,
) -> Any:
    if not decision.applied or not decision.selected_model:
        return request_body

    if not isinstance(request_body, dict):
        return request_body

    routed_body = dict(request_body)
    routed_body["model"] = decision.selected_model
    return routed_body


async def forward_without_logging_or_cache(
    *,
    request_id: str,
    timestamp: str,
    started: float,
    method: str,
    proxy_path: str,
    target_base_url: str,
    target_url: str,
    query_params: dict[str, Any],
    raw_body: bytes,
    request_headers: dict[str, str],
    request_headers_redacted: dict[str, str],
    request_body: Any,
    metadata: dict[str, Any],
    upstream_name: str | None,
) -> Response:
    try:
        upstream_headers = filter_upstream_request_headers(request_headers)
        upstream_auth_token = get_upstream_auth_token(upstream_name)
        if upstream_auth_token:
            upstream_headers["Authorization"] = f"Bearer {upstream_auth_token}"

        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            upstream_response = await client.request(
                method=method,
                url=target_url,
                params=query_params,
                content=raw_body,
                headers=upstream_headers,
            )

        response_content_type = upstream_response.headers.get("content-type")
        elapsed_ms = round((time.time() - started) * 1000, 2)
        response_headers = filter_downstream_response_headers(
            dict(upstream_response.headers)
        )

        if should_record_history(proxy_path, method):
            await append_history(
                request_id=request_id,
                timestamp=timestamp,
                method=method,
                path=proxy_path,
                query=query_params,
                request_headers=request_headers_redacted,
                request_body=request_body,
                status_code=upstream_response.status_code,
                response_headers=redact_headers(response_headers),
                response_content=upstream_response.content,
                response_content_type=response_content_type,
                elapsed_ms=elapsed_ms,
                cache_info={
                    "enabled": cache_is_enabled(),
                    "mode": CACHE_MODE,
                    "path_cacheable": False,
                    "hit": False,
                    "stored": False,
                    "cache_key": None,
                    "bypass": "embedding",
                    "workflow": metadata.get("workflow"),
                    "routing": metadata.get("routing"),
                },
                metadata=metadata,
                bypass=True,
            )

        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            headers=response_headers,
            media_type=response_content_type,
        )

    except Exception as exc:
        elapsed_ms = round((time.time() - started) * 1000, 2)
        error_body = {
            "error": "Ollama proxy failed during bypass forwarding",
            "detail": repr(exc),
            "upstream_base_url": target_base_url,
            "target_url": target_url,
            "hint": (
                "Check the configured upstream base URL. If proxy and the "
                "default Ollama server are on the same machine, use "
                "http://127.0.0.1:11434. Also check for typos such as "
                "m4.lcoal instead of m4.local."
            ),
        }
        if should_record_history(proxy_path, method):
            await append_history(
                request_id=request_id,
                timestamp=timestamp,
                method=method,
                path=proxy_path,
                query=query_params,
                request_headers=request_headers_redacted,
                request_body=request_body,
                status_code=502,
                response_headers={},
                response_content=stable_json(error_body).encode("utf-8"),
                response_content_type="application/json",
                elapsed_ms=elapsed_ms,
                cache_info={
                    "enabled": cache_is_enabled(),
                    "mode": CACHE_MODE,
                    "path_cacheable": False,
                    "hit": False,
                    "stored": False,
                    "cache_key": None,
                    "bypass": "embedding",
                    "workflow": metadata.get("workflow"),
                    "routing": metadata.get("routing"),
                },
                metadata=metadata,
                error=repr(exc),
                bypass=True,
            )
        return JSONResponse(
            status_code=502,
            content=error_body,
        )

# =============================================================================
# Cache Helpers
# =============================================================================

def canonical_request_body(raw_body: bytes) -> Any:
    parsed = safe_parse_json(raw_body)

    if isinstance(parsed, (dict, list)):
        return parsed

    return {
        "__raw_text__": parsed,
    }


def build_cache_key(
    *,
    method: str,
    path: str,
    query: dict[str, Any],
    upstream_body: bytes,
    request_body: Any,
    request_headers: dict[str, str],
) -> tuple[str, dict[str, Any]]:
    workflow_cache_key = get_workflow_cache_key(
        request_headers=request_headers,
        request_body=request_body,
    )

    model_name = None
    if isinstance(request_body, dict):
        model_name = request_body.get("model")

    use_workflow_key = (
        CACHE_KEY_STRATEGY in {"workflow", "hybrid"}
        and workflow_cache_key is not None
    )

    if use_workflow_key:
        payload = {
            "cache_key_version": CACHE_KEY_VERSION,
            "strategy": "workflow",
            "method": method.upper(),
            "path": path,
            "query": query,
            "workflow_cache_key": workflow_cache_key,
            # Include model so a Gemma response is never reused for Qwen, etc.
            "model": model_name,
        }

        key_info = {
            "strategy": "workflow",
            "workflow_cache_key_present": True,
            "workflow_cache_key_hash": hashlib.sha256(
                workflow_cache_key.encode("utf-8")
            ).hexdigest(),
            "model": model_name,
        }
    else:
        payload = {
            "cache_key_version": CACHE_KEY_VERSION,
            "strategy": "exact",
            "method": method.upper(),
            "path": path,
            "query": query,
            "body": canonical_request_body(upstream_body),
        }

        key_info = {
            "strategy": "exact",
            "workflow_cache_key_present": workflow_cache_key is not None,
            "workflow_cache_key_usable": False,
            "model": model_name,
        }

        if CACHE_KEY_STRATEGY == "workflow" and workflow_cache_key is None:
            key_info["workflow_key_missing_fallback"] = "exact"

    cache_key = hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()

    return cache_key, key_info

def path_is_cacheable(path: str, method: str) -> bool:
    if method.upper() != "POST":
        return False

    return any(path.startswith(prefix) for prefix in CACHE_ENABLED_PATH_PREFIXES)


def should_record_history(path: str, method: str) -> bool:
    return path_is_cacheable(path, method)


def cache_is_enabled() -> bool:
    return CACHE_MODE in {"read_write", "read_only", "refresh"}


def cache_can_read() -> bool:
    return CACHE_MODE in {"read_write", "read_only"}


def cache_can_write() -> bool:
    return CACHE_MODE in {"read_write", "refresh"}


def init_cache_db() -> None:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(CACHE_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ollama_response_cache (
                cache_key TEXT PRIMARY KEY,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                query_json TEXT NOT NULL,
                request_body_json TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                response_headers_json TEXT NOT NULL,
                response_content BLOB NOT NULL,
                response_content_type TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                elapsed_ms_original REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )

        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(ollama_response_cache)")
        }
        if "metadata_json" not in columns:
            conn.execute(
                """
                ALTER TABLE ollama_response_cache
                ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'
                """
            )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_response_cache_path
            ON ollama_response_cache(path)
            """
        )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_response_cache_updated_at
            ON ollama_response_cache(updated_at)
            """
        )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_response_cache_metadata
            ON ollama_response_cache(metadata_json)
            """
        )


def cache_get(cache_key: str) -> dict[str, Any] | None:
    with sqlite3.connect(CACHE_DB) as conn:
        row = conn.execute(
            """
            SELECT
                status_code,
                response_headers_json,
                response_content,
                response_content_type,
                created_at,
                updated_at,
                hit_count,
                elapsed_ms_original,
                metadata_json
            FROM ollama_response_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()

        if row is None:
            return None

        conn.execute(
            """
            UPDATE ollama_response_cache
            SET hit_count = hit_count + 1,
                updated_at = ?
            WHERE cache_key = ?
            """,
            (now_iso(), cache_key),
        )

    return {
        "status_code": row[0],
        "response_headers": json.loads(row[1]),
        "response_content": row[2],
        "response_content_type": row[3],
        "created_at": row[4],
        "updated_at": row[5],
        "hit_count": row[6],
        "elapsed_ms_original": row[7],
        "metadata": safe_parse_json(row[8].encode("utf-8")),
    }


def cache_set(
    *,
    cache_key: str,
    method: str,
    path: str,
    query: dict[str, Any],
    request_body: Any,
    status_code: int,
    response_headers: dict[str, str],
    response_content: bytes,
    response_content_type: str | None,
    elapsed_ms_original: float,
    metadata: dict[str, Any] | None = None,
) -> None:
    now = now_iso()

    with sqlite3.connect(CACHE_DB) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ollama_response_cache (
                cache_key,
                method,
                path,
                query_json,
                request_body_json,
                status_code,
                response_headers_json,
                response_content,
                response_content_type,
                created_at,
                updated_at,
                hit_count,
                elapsed_ms_original,
                metadata_json
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                COALESCE(
                    (SELECT created_at FROM ollama_response_cache WHERE cache_key = ?),
                    ?
                ),
                ?,
                COALESCE(
                    (SELECT hit_count FROM ollama_response_cache WHERE cache_key = ?),
                    0
                ),
                ?,
                ?
            )
            """,
            (
                cache_key,
                method,
                path,
                stable_json(query),
                stable_json(request_body),
                status_code,
                stable_json(response_headers),
                response_content,
                response_content_type,
                cache_key,
                now,
                now,
                cache_key,
                elapsed_ms_original,
                stable_json(metadata or {}),
            ),
        )


# =============================================================================
# Request History Helpers
# =============================================================================

def init_history_db() -> None:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ollama_request_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL UNIQUE,
                timestamp TEXT NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                query_json TEXT NOT NULL,
                request_headers_json TEXT NOT NULL,
                request_body_json TEXT NOT NULL,
                status_code INTEGER,
                response_headers_json TEXT NOT NULL,
                response_content BLOB NOT NULL,
                response_content_type TEXT,
                elapsed_ms REAL NOT NULL,
                cache_key TEXT,
                cache_status TEXT NOT NULL,
                cache_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_request_history_timestamp
            ON ollama_request_history(timestamp)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_request_history_path
            ON ollama_request_history(path)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_request_history_cache_status
            ON ollama_request_history(cache_status)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ollama_request_history_metadata
            ON ollama_request_history(metadata_json)
            """
        )


def derive_cache_status(
    *,
    cache_info: dict[str, Any],
    error: str | None = None,
    bypass: bool = False,
) -> str:
    if error is not None:
        return "error"

    if bypass:
        return "bypass"

    if cache_info.get("hit") is True:
        return "hit"

    if cache_info.get("stored") is True:
        return "stored"

    inflight = cache_info.get("inflight")
    if isinstance(inflight, dict) and inflight.get("joined_existing") is True:
        return "inflight_joined"

    if not cache_info.get("enabled"):
        return "cache_disabled"

    if not cache_info.get("path_cacheable"):
        return "non_cacheable"

    if cache_info.get("cache_key"):
        return "miss_not_stored"

    return "unknown"


def history_set(
    *,
    request_id: str,
    timestamp: str,
    method: str,
    path: str,
    query: dict[str, Any],
    request_headers: dict[str, str],
    request_body: Any,
    status_code: int | None,
    response_headers: dict[str, str],
    response_content: bytes,
    response_content_type: str | None,
    elapsed_ms: float,
    cache_info: dict[str, Any],
    metadata: dict[str, Any],
    error: str | None = None,
    bypass: bool = False,
) -> None:
    if not HISTORY_ENABLED:
        return

    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    cache_status = derive_cache_status(
        cache_info=cache_info,
        error=error,
        bypass=bypass,
    )

    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ollama_request_history (
                request_id,
                timestamp,
                method,
                path,
                query_json,
                request_headers_json,
                request_body_json,
                status_code,
                response_headers_json,
                response_content,
                response_content_type,
                elapsed_ms,
                cache_key,
                cache_status,
                cache_json,
                metadata_json,
                error,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                timestamp,
                method,
                path,
                stable_json(query),
                stable_json(request_headers),
                stable_json(request_body),
                status_code,
                stable_json(response_headers),
                response_content,
                response_content_type,
                elapsed_ms,
                cache_info.get("cache_key"),
                cache_status,
                stable_json(cache_info),
                stable_json(metadata),
                error,
                now_iso(),
            ),
        )


async def append_history(
    **kwargs,
) -> None:
    if not HISTORY_ENABLED:
        return

    async with history_lock:
        init_history_db()
        history_set(**kwargs)


# =============================================================================
# Response Parsing + Readable Log
# =============================================================================

def parse_response_body_for_log(content: bytes, content_type: str | None) -> Any:
    if not content:
        return None

    text = content.decode("utf-8", errors="replace")

    if content_type and "application/json" in content_type.lower():
        try:
            return json.loads(text)
        except Exception:
            return text

    # Ollama streaming often returns NDJSON:
    # {"model": "...", "message": ...}
    # {"model": "...", "done": true}
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if lines and all(line.startswith("{") and line.endswith("}") for line in lines):
        parsed_lines = []

        for line in lines:
            try:
                parsed_lines.append(json.loads(line))
            except Exception:
                return text

        return {
            "streaming_ndjson": True,
            "chunks": parsed_lines,
        }

    return text


def request_expects_json_response(request_body: Any) -> bool:
    """Return True when the request expects assistant output to be valid JSON."""

    if not isinstance(request_body, dict):
        return False

    # OpenAI-compatible JSON mode / structured outputs.
    response_format = request_body.get("response_format")
    if isinstance(response_format, dict):
        response_format_type = str(response_format.get("type", "")).lower()
        if response_format_type in {"json_object", "json_schema"}:
            return True

        if "json_schema" in response_format:
            return True

    # Ollama native JSON mode:
    #   {"format": "json"}
    #   {"format": {...json schema...}}
    ollama_format = request_body.get("format")
    if isinstance(ollama_format, str) and ollama_format.lower() == "json":
        return True

    if isinstance(ollama_format, (dict, list)):
        return True

    if not CACHE_VALIDATE_JSON_PROMPTS:
        return False

    # Many existing platform prompts enforce JSON through system text rather than
    # provider-native JSON mode. Use conservative phrase matching so these calls
    # are protected from caching malformed/truncated structured responses.
    messages = request_body.get("messages")
    if not isinstance(messages, list):
        return False

    system_text_parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role", "")).lower()
        if role not in {"system", "developer"}:
            continue

        content = message.get("content")
        if isinstance(content, str):
            system_text_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    system_text_parts.append(item["text"])

    system_text = "\n".join(system_text_parts).lower()

    json_prompt_markers = (
        "return exactly one json object",
        "return only json",
        "json only",
        "valid json",
        "json schema",
        "first character must be {",
        "last character must be }",
    )

    return any(marker in system_text for marker in json_prompt_markers)


def _iter_response_choices(response_body: Any) -> list[dict[str, Any]]:
    if isinstance(response_body, dict) and isinstance(response_body.get("choices"), list):
        return [
            choice
            for choice in response_body["choices"]
            if isinstance(choice, dict)
        ]

    return []


def extract_finish_reasons(response_body: Any) -> list[str]:
    """Extract finish/done reasons from OpenAI-compatible or Ollama responses."""

    reasons: list[str] = []

    for choice in _iter_response_choices(response_body):
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            reasons.append(str(finish_reason).lower())

    if isinstance(response_body, dict):
        done_reason = response_body.get("done_reason")
        if done_reason is not None:
            reasons.append(str(done_reason).lower())

        # Streaming NDJSON parsed by parse_response_body_for_log().
        chunks = response_body.get("chunks")
        if response_body.get("streaming_ndjson") is True and isinstance(chunks, list):
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    continue

                done_reason = chunk.get("done_reason")
                if done_reason is not None:
                    reasons.append(str(done_reason).lower())

                for choice in _iter_response_choices(chunk):
                    finish_reason = choice.get("finish_reason")
                    if finish_reason is not None:
                        reasons.append(str(finish_reason).lower())

    return reasons


def extract_assistant_texts(response_body: Any) -> list[str]:
    """Extract generated assistant text from common Ollama/OpenAI response shapes."""

    texts: list[str] = []

    for choice in _iter_response_choices(response_body):
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)

        text = choice.get("text")
        if isinstance(text, str):
            texts.append(text)

    if isinstance(response_body, dict):
        message = response_body.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)

        response = response_body.get("response")
        if isinstance(response, str):
            texts.append(response)

        # Streaming NDJSON parsed by parse_response_body_for_log().
        chunks = response_body.get("chunks")
        if response_body.get("streaming_ndjson") is True and isinstance(chunks, list):
            streamed_parts: list[str] = []

            for chunk in chunks:
                if not isinstance(chunk, dict):
                    continue

                chunk_message = chunk.get("message")
                if isinstance(chunk_message, dict):
                    content = chunk_message.get("content")
                    if isinstance(content, str):
                        streamed_parts.append(content)

                chunk_response = chunk.get("response")
                if isinstance(chunk_response, str):
                    streamed_parts.append(chunk_response)

                for choice in _iter_response_choices(chunk):
                    delta = choice.get("delta")
                    if isinstance(delta, dict):
                        content = delta.get("content")
                        if isinstance(content, str):
                            streamed_parts.append(content)

                    message = choice.get("message")
                    if isinstance(message, dict):
                        content = message.get("content")
                        if isinstance(content, str):
                            streamed_parts.append(content)

                    text = choice.get("text")
                    if isinstance(text, str):
                        streamed_parts.append(text)

            if streamed_parts:
                texts.append("".join(streamed_parts))

    return texts


def validate_response_before_cache(
    *,
    status_code: int,
    request_body: Any,
    response_body: Any,
) -> tuple[bool, str | None]:
    """Return whether an upstream response is safe to store in cache.

    Rules:
    - HTTP status must be 2xx.
    - finish_reason must not be "length".
    - generated assistant content must be non-empty.
    - if request expects JSON, generated content must parse as valid JSON.
    """

    if not 200 <= status_code < 300:
        return False, f"http_status_not_2xx:{status_code}"

    if not isinstance(response_body, dict):
        return False, "response_body_not_json_object"

    finish_reasons = extract_finish_reasons(response_body)
    if any(reason == "length" for reason in finish_reasons):
        return False, "finish_reason_length"

    assistant_texts = extract_assistant_texts(response_body)
    non_empty_texts = [text.strip() for text in assistant_texts if text.strip()]

    if not non_empty_texts:
        return False, "empty_message_content"

    if request_expects_json_response(request_body):
        for text in non_empty_texts:
            try:
                json.loads(text)
            except Exception:
                return False, "invalid_json_message_content"

    return True, None



def build_readable_entry(
    *,
    request_id: str,
    timestamp: str,
    method: str,
    path: str,
    query: dict[str, Any],
    request_headers: dict[str, str],
    request_body: Any,
    status_code: int | None,
    elapsed_ms: float,
    response_headers: dict[str, str] | None,
    response_body: Any,
    cache: dict[str, Any],
    error: str | None = None,
) -> str:
    separator = "=" * 100
    section_separator = "-" * 36

    metadata = {
        "request_id": request_id,
        "timestamp": timestamp,
        "method": method,
        "path": path,
        "query": query,
        "status_code": status_code,
        "elapsed_ms": elapsed_ms,
        "cache": cache,
        "error": error,
    }

    request_block = {
        "headers": request_headers,
        "body": truncate_for_log(request_body),
    }

    response_block = {
        "headers": response_headers or {},
        "body": truncate_for_log(response_body),
    }

    return (
        f"\n{separator}\n"
        f"REQUEST ID : {request_id}\n"
        f"TIMESTAMP  : {timestamp}\n"
        f"METHOD     : {method}\n"
        f"PATH       : {path}\n"
        f"STATUS     : {status_code if status_code is not None else 'ERROR'}\n"
        f"ELAPSED    : {elapsed_ms} ms\n"
        f"CACHE MODE : {cache.get('mode')}\n"
        f"CACHE HIT  : {cache.get('hit')}\n"
        f"CACHE KEY  : {cache.get('cache_key')}\n"
        f"{separator}\n\n"
        f"{section_separator} METADATA {section_separator}\n"
        f"{pretty_json(metadata)}\n\n"
        f"{section_separator} REQUEST {section_separator}\n"
        f"{pretty_json(request_block)}\n\n"
        f"{section_separator} RESPONSE {section_separator}\n"
        f"{pretty_json(response_block)}\n"
        f"{separator}\n"
        f"END REQUEST ID: {request_id}\n"
        f"{separator}\n"
    )


async def append_readable_log(entry: str) -> None:
    async with log_lock:
        with READABLE_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(entry)
            f.flush()


# =============================================================================
# Startup + Debug Endpoints
# =============================================================================

@app.on_event("startup")
async def startup() -> None:
    if cache_is_enabled():
        init_cache_db()
    if HISTORY_ENABLED:
        init_history_db()


@app.get("/__proxy/health")
async def health() -> JSONResponse:
    active_calls = await active_call_snapshot()

    return JSONResponse(
        {
            "status": "ok",
            "brand_name": APP_BRAND_NAME,
            "version": APP_VERSION,
            "github_url": APP_GITHUB_URL,
            "ollama_base_url": get_default_upstream_base_url(),
            "cache_mode": CACHE_MODE,
            "cache_enabled": cache_is_enabled(),
            "cache_db": str(CACHE_DB),
            "history_enabled": HISTORY_ENABLED,
            "history_db": str(HISTORY_DB),
            "log_file": str(READABLE_LOG_FILE),
            "bypass_embedding_calls": BYPASS_EMBEDDING_CALLS,
            "embedding_path_prefixes": list(EMBEDDING_PATH_PREFIXES),
            "embedding_model_patterns": list(EMBEDDING_MODEL_PATTERNS),
            "cache_key_strategy": CACHE_KEY_STRATEGY,
            "workflow_cache_key_header": WORKFLOW_CACHE_KEY_HEADER,
            "inflight_dedup_enabled": INFLIGHT_DEDUP_ENABLED,
            "inflight_request_count": len(inflight_tasks),
            "active_proxy_call_count": active_calls["count"],
            "active_proxy_calls": active_calls["calls"],
            "routing": {
                "enabled": routing_is_enabled(),
                "config_path": ROUTING_CONFIG_PATH or None,
                "config_error": ROUTING_CONFIG.get("load_error"),
                "rule_count": len(ROUTING_CONFIG.get("rules", []))
                if isinstance(ROUTING_CONFIG.get("rules"), list)
                else 0,
                "profile_count": len(ROUTING_CONFIG.get("profiles", {}))
                if isinstance(ROUTING_CONFIG.get("profiles"), dict)
                else 0,
                "default_model": ROUTING_CONFIG.get("default_model"),
                "upstreams": get_upstream_summaries(),
            },
            "workflow_headers": {
                "project": PROJECT_HEADER,
                "profile": PROFILE_HEADER,
                "workflow": WORKFLOW_HEADER,
                "trace_id": TRACE_ID_HEADER,
                "step": STEP_HEADER,
            },
        }
    )


@app.get("/__proxy/cache/stats")
async def cache_stats() -> JSONResponse:
    if not CACHE_DB.exists():
        return JSONResponse(
            {
                "cache_mode": CACHE_MODE,
                "cache_db": str(CACHE_DB),
                "entries": 0,
                "hits": 0,
                "by_path": [],
            }
        )

    with sqlite3.connect(CACHE_DB) as conn:
        entries = conn.execute(
            "SELECT COUNT(*) FROM ollama_response_cache"
        ).fetchone()[0]

        hits = conn.execute(
            "SELECT COALESCE(SUM(hit_count), 0) FROM ollama_response_cache"
        ).fetchone()[0]

        by_path = conn.execute(
            """
            SELECT path, COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS hits
            FROM ollama_response_cache
            GROUP BY path
            ORDER BY entries DESC
            """
        ).fetchall()

    return JSONResponse(
        {
            "cache_mode": CACHE_MODE,
            "cache_db": str(CACHE_DB),
            "entries": entries,
            "hits": hits,
            "by_path": [
                {
                    "path": row[0],
                    "entries": row[1],
                    "hits": row[2],
                }
                for row in by_path
            ],
        }
    )


def get_model_from_request_body(request_body: Any) -> str | None:
    if not isinstance(request_body, dict):
        return None

    model = request_body.get("model")
    if model is not None:
        return str(model)

    return None


def cache_entry_summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    request_body = safe_parse_json(row["request_body_json"].encode("utf-8"))
    metadata = safe_parse_json(row["metadata_json"].encode("utf-8"))
    workflow = metadata.get("workflow", {}) if isinstance(metadata, dict) else {}

    return {
        "cache_key": row["cache_key"],
        "cache_key_short": row["cache_key"][:12],
        "method": row["method"],
        "path": row["path"],
        "model": get_model_from_request_body(request_body),
        "status_code": row["status_code"],
        "response_content_type": row["response_content_type"],
        "response_bytes": row["response_bytes"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "hit_count": row["hit_count"],
        "elapsed_ms_original": row["elapsed_ms_original"],
        "workflow": workflow,
        "routing": metadata.get("routing") if isinstance(metadata, dict) else None,
    }


@app.get("/__proxy/cache/entries")
async def cache_entries(
    q: str = "",
    path: str = "",
    status: str = "",
    project: str = "",
    profile: str = "",
    workflow: str = "",
    trace_id: str = "",
    limit: int = 100,
) -> JSONResponse:
    if not CACHE_DB.exists():
        return JSONResponse(
            {
                "cache_mode": CACHE_MODE,
                "cache_db": str(CACHE_DB),
                "entries": [],
                "limit": limit,
            }
        )

    limit = max(1, min(limit, 500))
    clauses: list[str] = []
    params: list[Any] = []

    if q.strip():
        pattern = f"%{q.strip()}%"
        clauses.append(
            """
            (
                cache_key LIKE ?
                OR path LIKE ?
                OR query_json LIKE ?
                OR request_body_json LIKE ?
                OR CAST(response_content AS TEXT) LIKE ?
            )
            """
        )
        params.extend([pattern, pattern, pattern, pattern, pattern])

    if path.strip():
        clauses.append("path = ?")
        params.append(path.strip())

    if status.strip():
        try:
            status_code = int(status.strip())
        except ValueError:
            status_code = None

        if status_code is not None:
            clauses.append("status_code = ?")
            params.append(status_code)

    metadata_filters = {
        "project": project,
        "profile": profile,
        "workflow": workflow,
        "trace_id": trace_id,
    }
    for metadata_key, metadata_value in metadata_filters.items():
        if not metadata_value.strip():
            continue

        clauses.append("metadata_json LIKE ?")
        params.append(f'%"{metadata_key}":"{metadata_value.strip()}"%')

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with sqlite3.connect(CACHE_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT
                cache_key,
                method,
                path,
                status_code,
                response_content_type,
                length(response_content) AS response_bytes,
                created_at,
                updated_at,
                hit_count,
                elapsed_ms_original,
                request_body_json,
                query_json,
                metadata_json
            FROM ollama_response_cache
            {where_sql}
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (*params, limit),
        ).fetchall()

    return JSONResponse(
        {
            "cache_mode": CACHE_MODE,
            "cache_db": str(CACHE_DB),
            "limit": limit,
            "entries": [cache_entry_summary_from_row(row) for row in rows],
        }
    )


@app.get("/__proxy/cache/entry/{cache_key}")
async def cache_entry_detail(cache_key: str) -> JSONResponse:
    if not CACHE_DB.exists():
        return JSONResponse(status_code=404, content={"error": "cache_db_not_found"})

    with sqlite3.connect(CACHE_DB) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                cache_key,
                method,
                path,
                query_json,
                request_body_json,
                status_code,
                response_headers_json,
                response_content,
                response_content_type,
                created_at,
                updated_at,
                hit_count,
                elapsed_ms_original,
                metadata_json
            FROM ollama_response_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()

    if row is None:
        return JSONResponse(status_code=404, content={"error": "cache_entry_not_found"})

    response_content = row["response_content"]
    response_content_type = row["response_content_type"]

    return JSONResponse(
        {
            "cache_key": row["cache_key"],
            "method": row["method"],
            "path": row["path"],
            "query": safe_parse_json(row["query_json"].encode("utf-8")),
            "request_body": safe_parse_json(row["request_body_json"].encode("utf-8")),
            "status_code": row["status_code"],
            "response_headers": safe_parse_json(
                row["response_headers_json"].encode("utf-8")
            ),
            "response_body": parse_response_body_for_log(
                response_content,
                response_content_type,
            ),
            "response_content_type": response_content_type,
            "response_bytes": len(response_content),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "hit_count": row["hit_count"],
            "elapsed_ms_original": row["elapsed_ms_original"],
            "metadata": safe_parse_json(row["metadata_json"].encode("utf-8")),
        }
    )


def history_entry_summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    request_body = safe_parse_json(row["request_body_json"].encode("utf-8"))
    metadata = safe_parse_json(row["metadata_json"].encode("utf-8"))
    workflow = metadata.get("workflow", {}) if isinstance(metadata, dict) else {}

    return {
        "request_id": row["request_id"],
        "request_id_short": row["request_id"][:12],
        "cache_key": row["cache_key"],
        "cache_key_short": row["cache_key"][:12] if row["cache_key"] else None,
        "method": row["method"],
        "path": row["path"],
        "model": get_model_from_request_body(request_body),
        "status_code": row["status_code"],
        "response_content_type": row["response_content_type"],
        "response_bytes": row["response_bytes"],
        "timestamp": row["timestamp"],
        "elapsed_ms": row["elapsed_ms"],
        "cache_status": row["cache_status"],
        "workflow": workflow,
        "routing": metadata.get("routing") if isinstance(metadata, dict) else None,
        "error": row["error"],
    }


@app.get("/__proxy/history/stats")
async def history_stats() -> JSONResponse:
    if not HISTORY_DB.exists():
        return JSONResponse(
            {
                "history_enabled": HISTORY_ENABLED,
                "history_db": str(HISTORY_DB),
                "entries": 0,
                "by_cache_status": [],
            }
        )

    with sqlite3.connect(HISTORY_DB) as conn:
        entries = conn.execute(
            "SELECT COUNT(*) FROM ollama_request_history"
        ).fetchone()[0]
        by_cache_status = conn.execute(
            """
            SELECT cache_status, COUNT(*) AS entries
            FROM ollama_request_history
            GROUP BY cache_status
            ORDER BY entries DESC
            """
        ).fetchall()

    return JSONResponse(
        {
            "history_enabled": HISTORY_ENABLED,
            "history_db": str(HISTORY_DB),
            "entries": entries,
            "by_cache_status": [
                {
                    "cache_status": row[0],
                    "entries": row[1],
                }
                for row in by_cache_status
            ],
        }
    )


@app.get("/__proxy/history/entries")
async def history_entries(
    q: str = "",
    path: str = "",
    status: str = "",
    cache_status: str = "",
    project: str = "",
    profile: str = "",
    workflow: str = "",
    trace_id: str = "",
    limit: int = 100,
) -> JSONResponse:
    if not HISTORY_DB.exists():
        return JSONResponse(
            {
                "history_enabled": HISTORY_ENABLED,
                "history_db": str(HISTORY_DB),
                "entries": [],
                "limit": limit,
            }
        )

    limit = max(1, min(limit, 500))
    clauses: list[str] = []
    params: list[Any] = []

    if q.strip():
        pattern = f"%{q.strip()}%"
        clauses.append(
            """
            (
                request_id LIKE ?
                OR cache_key LIKE ?
                OR path LIKE ?
                OR query_json LIKE ?
                OR request_body_json LIKE ?
                OR CAST(response_content AS TEXT) LIKE ?
            )
            """
        )
        params.extend([pattern, pattern, pattern, pattern, pattern, pattern])

    if path.strip():
        clauses.append("path = ?")
        params.append(path.strip())

    if cache_status.strip():
        clauses.append("cache_status = ?")
        params.append(cache_status.strip())

    if status.strip():
        try:
            status_code = int(status.strip())
        except ValueError:
            status_code = None

        if status_code is not None:
            clauses.append("status_code = ?")
            params.append(status_code)

    metadata_filters = {
        "project": project,
        "profile": profile,
        "workflow": workflow,
        "trace_id": trace_id,
    }
    for metadata_key, metadata_value in metadata_filters.items():
        if not metadata_value.strip():
            continue

        clauses.append("metadata_json LIKE ?")
        params.append(f'%"{metadata_key}":"{metadata_value.strip()}"%')

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with sqlite3.connect(HISTORY_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT
                request_id,
                method,
                path,
                status_code,
                response_content_type,
                length(response_content) AS response_bytes,
                timestamp,
                elapsed_ms,
                cache_key,
                cache_status,
                request_body_json,
                metadata_json,
                error
            FROM ollama_request_history
            {where_sql}
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            (*params, limit),
        ).fetchall()

    return JSONResponse(
        {
            "history_enabled": HISTORY_ENABLED,
            "history_db": str(HISTORY_DB),
            "limit": limit,
            "entries": [history_entry_summary_from_row(row) for row in rows],
        }
    )


@app.get("/__proxy/history/entry/{request_id}")
async def history_entry_detail(request_id: str) -> JSONResponse:
    if not HISTORY_DB.exists():
        return JSONResponse(status_code=404, content={"error": "history_db_not_found"})

    with sqlite3.connect(HISTORY_DB) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                request_id,
                timestamp,
                method,
                path,
                query_json,
                request_headers_json,
                request_body_json,
                status_code,
                response_headers_json,
                response_content,
                response_content_type,
                elapsed_ms,
                cache_key,
                cache_status,
                cache_json,
                metadata_json,
                error,
                created_at
            FROM ollama_request_history
            WHERE request_id = ?
            """,
            (request_id,),
        ).fetchone()

    if row is None:
        return JSONResponse(status_code=404, content={"error": "history_entry_not_found"})

    response_content = row["response_content"]
    response_content_type = row["response_content_type"]

    return JSONResponse(
        {
            "request_id": row["request_id"],
            "timestamp": row["timestamp"],
            "method": row["method"],
            "path": row["path"],
            "query": safe_parse_json(row["query_json"].encode("utf-8")),
            "request_headers": safe_parse_json(
                row["request_headers_json"].encode("utf-8")
            ),
            "request_body": safe_parse_json(row["request_body_json"].encode("utf-8")),
            "status_code": row["status_code"],
            "response_headers": safe_parse_json(
                row["response_headers_json"].encode("utf-8")
            ),
            "response_body": parse_response_body_for_log(
                response_content,
                response_content_type,
            ),
            "response_content_type": response_content_type,
            "response_bytes": len(response_content),
            "elapsed_ms": row["elapsed_ms"],
            "cache_key": row["cache_key"],
            "cache_status": row["cache_status"],
            "cache": safe_parse_json(row["cache_json"].encode("utf-8")),
            "metadata": safe_parse_json(row["metadata_json"].encode("utf-8")),
            "error": row["error"],
            "created_at": row["created_at"],
        }
    )


@app.get("/__proxy/cache/ui")
async def cache_ui() -> HTMLResponse:
    return HTMLResponse(
        """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ollama Proxy Cache</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f4f6f8;
      --panel: #ffffff;
      --panel-soft: #f9fafb;
      --line: #d8dee6;
      --line-strong: #b9c2ce;
      --text: #17202a;
      --muted: #647283;
      --muted-strong: #475569;
      --accent: #1769aa;
      --accent-soft: #e8f2fb;
      --success: #237a57;
      --success-soft: #e9f6ef;
      --warning: #9a5b13;
      --warning-soft: #fff4df;
      --danger: #b42318;
      --danger-soft: #fdeceb;
      --neutral-soft: #eef2f6;
      --route-soft: #eef5ff;
      --route-text: #245b9c;
      --dim-soft: #f1f5f9;
      --code: #111827;
      --code-text: #e5e7eb;
      --input: #ffffff;
      --modal-overlay: rgba(15, 23, 42, 0.48);
      --shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
    }
    html[data-theme="dark"] {
      color-scheme: dark;
      --bg: #0f172a;
      --panel: #111c2e;
      --panel-soft: #16233a;
      --line: #2a3a52;
      --line-strong: #40536f;
      --text: #e6edf7;
      --muted: #91a0b7;
      --muted-strong: #b5c0d0;
      --accent: #5aa7e8;
      --accent-soft: #173450;
      --success: #6fd3a2;
      --success-soft: #113829;
      --warning: #f0bd68;
      --warning-soft: #3b2d14;
      --danger: #ff8a80;
      --danger-soft: #421f22;
      --neutral-soft: #223047;
      --route-soft: #173450;
      --route-text: #94c5f4;
      --dim-soft: #18243a;
      --code: #050914;
      --code-text: #dbeafe;
      --input: #0d1728;
      --modal-overlay: rgba(2, 6, 23, 0.72);
      --shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 18px 24px 14px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    .topbar {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }
    h1 {
      margin: 0;
      font-size: 21px;
      font-weight: 650;
      letter-spacing: 0;
    }
    .subtitle {
      margin-top: 4px;
      color: var(--muted);
      font-size: 13px;
    }
    .actions {
      display: flex;
      gap: 8px;
      align-items: center;
    }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(130px, 1fr));
      gap: 10px;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
      background: var(--panel-soft);
      min-width: 0;
    }
    .metric-label {
      color: var(--muted);
      font-size: 11px;
      font-weight: 650;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .metric-value {
      margin-top: 4px;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 16px;
      font-weight: 700;
    }
    main {
      display: grid;
      grid-template-columns: minmax(390px, 40%) minmax(0, 1fr);
      gap: 16px;
      padding: 16px 24px 24px;
      height: calc(100vh - 189px);
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      min-height: 0;
      overflow: hidden;
      box-shadow: var(--shadow);
    }
    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
    }
    .panel-title {
      font-size: 13px;
      font-weight: 700;
    }
    .panel-note {
      color: var(--muted);
      font-size: 12px;
    }
    .view-tabs {
      display: flex;
      gap: 6px;
      align-items: center;
    }
    .view-tab {
      width: auto;
      height: 30px;
      padding: 0 10px;
      background: var(--input);
      color: var(--muted-strong);
      border-color: var(--line);
    }
    .view-tab.active {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }
    .filters {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-soft);
    }
    .filters.hidden {
      display: none;
    }
    .field {
      min-width: 0;
    }
    .field.wide {
      grid-column: span 2;
    }
    label {
      display: block;
      margin-bottom: 4px;
      color: var(--muted-strong);
      font-size: 11px;
      font-weight: 650;
      letter-spacing: 0.02em;
      text-transform: uppercase;
    }
    input, select, button {
      width: 100%;
      height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 10px;
      font: inherit;
      font-size: 13px;
      background: var(--input);
      color: var(--text);
    }
    input:focus {
      outline: 2px solid rgba(23, 105, 170, 0.18);
      border-color: var(--accent);
    }
    button {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
      cursor: pointer;
      font-weight: 600;
    }
    button.secondary {
      background: var(--input);
      color: var(--text);
      border-color: var(--line-strong);
    }
    button.danger {
      background: var(--danger);
      color: #fff;
      border-color: var(--danger);
    }
    button.ghost {
      width: auto;
      background: transparent;
      color: var(--accent);
      border-color: transparent;
    }
    .filter-actions {
      display: flex;
      gap: 8px;
      align-items: end;
    }
    .list {
      height: calc(100% - 179px);
      overflow: auto;
    }
    .list.expanded {
      height: calc(100% - 57px);
    }
    .entry {
      width: 100%;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px 10px;
      padding: 12px 14px;
      border: 0;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
      color: var(--text);
      text-align: left;
      cursor: pointer;
      min-height: 86px;
    }
    .entry:hover { background: var(--panel-soft); }
    .entry.active {
      background: var(--accent-soft);
      box-shadow: inset 3px 0 0 var(--accent);
    }
    .entry.cache-hit, .entry.cache-stored {
      box-shadow: inset 3px 0 0 var(--success);
    }
    .entry.non-cached {
      box-shadow: inset 3px 0 0 var(--warning);
    }
    .entry.cache-error {
      box-shadow: inset 3px 0 0 var(--danger);
    }
    .entry-title {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
      font-size: 13px;
    }
    .entry-path {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--muted);
      font-size: 12px;
    }
    .entry-meta {
      grid-column: 1 / -1;
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      align-items: center;
    }
    .pill {
      border-radius: 999px;
      padding: 3px 8px;
      background: var(--neutral-soft);
      color: var(--muted-strong);
      font-size: 12px;
      font-weight: 650;
      align-self: start;
      white-space: nowrap;
    }
    .pill.ok { background: var(--success-soft); color: var(--success); }
    .pill.warn { background: var(--warning-soft); color: var(--warning); }
    .pill.err { background: var(--danger-soft); color: var(--danger); }
    .pill.route { background: var(--route-soft); color: var(--route-text); }
    .pill.cached { background: var(--success-soft); color: var(--success); }
    .pill.uncached { background: var(--warning-soft); color: var(--warning); }
    .pill.dim { background: var(--dim-soft); color: var(--muted); }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .detail {
      height: 100%;
      overflow: auto;
      padding: 0;
    }
    .detail-head {
      padding: 16px 18px 12px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-soft);
    }
    .detail-title-row {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }
    .detail h2 {
      margin: 0;
      min-width: 0;
      overflow-wrap: anywhere;
      font-size: 18px;
      line-height: 1.3;
      letter-spacing: 0;
    }
    .detail-sub {
      color: var(--muted);
      font-size: 12px;
    }
    .kv {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      font-size: 13px;
    }
    .kv-item {
      min-width: 0;
      padding: 9px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
    }
    .kv-label {
      color: var(--muted);
      font-size: 11px;
      font-weight: 650;
      text-transform: uppercase;
    }
    .kv-value {
      margin-top: 3px;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 650;
    }
    .tabs {
      display: flex;
      gap: 4px;
      padding: 12px 18px 0;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
      position: sticky;
      top: 0;
      z-index: 1;
    }
    .tab {
      width: auto;
      height: 34px;
      color: var(--text);
      background: transparent;
      border: 1px solid transparent;
      border-bottom: 0;
      border-radius: 6px 6px 0 0;
      padding: 0 12px;
    }
    .tab.active {
      background: var(--panel-soft);
      border-color: var(--line);
      color: var(--accent);
    }
    .payload {
      padding: 14px 18px 18px;
      background: var(--panel);
    }
    .payload-toolbar {
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      margin-bottom: 8px;
    }
    .payload-toolbar button {
      width: auto;
      height: 32px;
    }
    pre {
      margin: 0;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--code);
      color: var(--code-text);
      overflow: auto;
      min-height: 420px;
      line-height: 1.45;
      font-size: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
    .empty {
      padding: 28px 14px;
      color: var(--muted);
      text-align: center;
    }
    .modal {
      position: fixed;
      inset: 0;
      z-index: 10;
      display: none;
      align-items: stretch;
      justify-content: center;
      padding: 24px;
      background: var(--modal-overlay);
    }
    .modal.open {
      display: flex;
    }
    .modal-panel {
      display: flex;
      flex-direction: column;
      width: min(1180px, 100%);
      max-height: 100%;
      background: var(--panel);
      border-radius: 8px;
      box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
      overflow: hidden;
    }
    .modal-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-soft);
    }
    .modal-title {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
      font-size: 13px;
    }
    .modal-actions {
      display: flex;
      gap: 8px;
      flex-shrink: 0;
    }
    .modal-actions button {
      width: auto;
      height: 32px;
    }
    .modal-body {
      min-height: 0;
      overflow: auto;
      padding: 14px;
      background: var(--panel);
    }
    .modal-body pre {
      min-height: calc(100vh - 150px);
      white-space: pre;
      overflow-wrap: normal;
    }
    .app-footer {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 16px;
      align-items: center;
      padding: 10px 24px;
      border-top: 1px solid var(--line);
      background: var(--panel);
      color: var(--muted);
      font-size: 12px;
    }
    .footer-meta,
    .footer-active {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      min-width: 0;
    }
    .footer-active {
      justify-content: flex-end;
    }
    .footer-link {
      color: var(--accent);
      text-decoration: none;
      font-weight: 650;
    }
    .footer-link:hover {
      text-decoration: underline;
    }
    .active-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: var(--success);
      box-shadow: 0 0 0 3px var(--success-soft);
    }
    .active-dot.busy {
      background: var(--warning);
      box-shadow: 0 0 0 3px var(--warning-soft);
    }
    .error { color: var(--danger); }
    @media (max-width: 1100px) {
      main {
        grid-template-columns: 1fr;
        height: auto;
      }
      .app-footer { grid-template-columns: 1fr; }
      .footer-active { justify-content: flex-start; }
      .panel { min-height: 420px; }
      .filters { grid-template-columns: 1fr 1fr; }
      .field.wide { grid-column: span 2; }
      .list { height: 460px; }
      .kv { grid-template-columns: 1fr 1fr; }
      .metric-grid { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 640px) {
      header { padding: 14px; }
      main { padding: 12px; }
      .topbar { display: block; }
      .actions { margin-top: 10px; }
      .filters, .metric-grid, .kv { grid-template-columns: 1fr; }
      .field.wide { grid-column: span 1; }
      .modal { padding: 10px; }
      .modal-body pre { min-height: calc(100vh - 130px); }
      .app-footer { padding: 10px 14px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <div>
        <h1>Ollama Proxy Cache</h1>
        <div class="subtitle">Inspectable LLM calls, routed models, workflow traces, and replayable payloads.</div>
      </div>
  <div class="actions">
      <button class="secondary" type="button" id="themeToggle">Dark</button>
      <button class="secondary" type="button" id="refresh">Refresh</button>
      <button class="danger" type="button" id="clearCache">Clear Cache</button>
      <button class="danger" type="button" id="clearHistory">Delete History</button>
    </div>
    </div>
    <div class="metric-grid" id="stats">
      <div class="metric"><div class="metric-label">History</div><div class="metric-value">Loading</div></div>
      <div class="metric"><div class="metric-label">Cache Entries</div><div class="metric-value">-</div></div>
      <div class="metric"><div class="metric-label">Cache Hits</div><div class="metric-value">-</div></div>
      <div class="metric"><div class="metric-label">History DB</div><div class="metric-value">-</div></div>
    </div>
  </header>
  <main>
    <section class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Proxy Calls</div>
          <div class="panel-note" id="resultSummary">No entries loaded yet</div>
        </div>
        <div class="view-tabs" aria-label="Entry view">
          <button class="view-tab active" type="button" id="browseView">Browse</button>
          <button class="view-tab" type="button" id="recentView">Recent 10</button>
        </div>
      </div>
      <form class="filters" id="filters">
        <div class="field wide">
          <label for="q">Search</label>
          <input id="q" type="search" placeholder="Key, path, request, response">
        </div>
        <div class="field">
          <label for="path">Path</label>
          <input id="path" type="text" placeholder="/api/chat">
        </div>
        <div class="field">
          <label for="status">Status</label>
          <input id="status" type="number" placeholder="200">
        </div>
        <div class="field">
          <label for="cache_status">Cache</label>
          <select id="cache_status">
            <option value="">Any</option>
            <option value="hit">Hit</option>
            <option value="stored">Stored</option>
            <option value="miss_not_stored">Miss not stored</option>
            <option value="non_cacheable">Non-cacheable</option>
            <option value="cache_disabled">Cache disabled</option>
            <option value="bypass">Bypass</option>
            <option value="inflight_joined">In-flight joined</option>
            <option value="error">Error</option>
          </select>
        </div>
        <div class="field">
          <label for="project">Project</label>
          <input id="project" type="text" placeholder="erp-codegen">
        </div>
        <div class="field">
          <label for="profile">Profile</label>
          <input id="profile" type="text" placeholder="rag-review">
        </div>
        <div class="field">
          <label for="workflow">Workflow</label>
          <input id="workflow" type="text" placeholder="invoice-fix">
        </div>
        <div class="field">
          <label for="trace_id">Trace ID</label>
          <input id="trace_id" type="text" placeholder="run-001">
        </div>
        <div class="field filter-actions">
          <button type="submit">Search</button>
          <button class="secondary" type="button" id="clearFilters">Clear</button>
        </div>
      </form>
      <div class="list" id="entries"></div>
    </section>
    <section class="panel">
      <div class="detail" id="detail">
        <div class="empty">Select a cache entry to review its request and response payloads.</div>
      </div>
    </section>
  </main>
  <footer class="app-footer">
    <div class="footer-meta">
      <strong id="footerBrand">Ollama Proxy</strong>
      <span id="footerVersion">v-</span>
      <a class="footer-link" id="footerGithub" href="#" target="_blank" rel="noreferrer">GitHub</a>
    </div>
    <div class="footer-active">
      <span class="active-dot" id="activeDot"></span>
      <span id="activeCalls">Active calls: loading</span>
    </div>
  </footer>
  <div class="modal" id="jsonModal" role="dialog" aria-modal="true" aria-labelledby="jsonModalTitle">
    <div class="modal-panel">
      <div class="modal-head">
        <div class="modal-title" id="jsonModalTitle">JSON Viewer</div>
        <div class="modal-actions">
          <button class="secondary" type="button" id="copyJson">Copy</button>
          <button type="button" id="closeJson">Close</button>
        </div>
      </div>
      <div class="modal-body">
        <pre id="jsonModalContent"></pre>
      </div>
    </div>
  </div>
  <script>
    const entriesEl = document.getElementById("entries");
    const detailEl = document.getElementById("detail");
    const statsEl = document.getElementById("stats");
    const resultSummaryEl = document.getElementById("resultSummary");
    const filtersEl = document.getElementById("filters");
    const jsonModalEl = document.getElementById("jsonModal");
    const jsonModalTitleEl = document.getElementById("jsonModalTitle");
    const jsonModalContentEl = document.getElementById("jsonModalContent");
    const themeToggleEl = document.getElementById("themeToggle");
    const footerBrandEl = document.getElementById("footerBrand");
    const footerVersionEl = document.getElementById("footerVersion");
    const footerGithubEl = document.getElementById("footerGithub");
    const activeDotEl = document.getElementById("activeDot");
    const activeCallsEl = document.getElementById("activeCalls");
    let selectedKey = null;
    let selectedDetail = null;
    let activeTab = "request_body";
    let activeView = "browse";

    function getPreferredTheme() {
      const stored = localStorage.getItem("ollamaProxyTheme");
      if (stored === "light" || stored === "dark") return stored;

      if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
        return "dark";
      }

      return "light";
    }

    function applyTheme(theme) {
      document.documentElement.dataset.theme = theme;
      themeToggleEl.textContent = theme === "dark" ? "Light" : "Dark";
      themeToggleEl.setAttribute("aria-label", `Switch to ${theme === "dark" ? "light" : "dark"} theme`);
      localStorage.setItem("ollamaProxyTheme", theme);
    }

    function jsonBlock(value) {
      try {
        if (value === undefined) return "null";
        const rendered = JSON.stringify(value, null, 2);
        return rendered === undefined ? "null" : rendered;
      } catch (error) {
        return JSON.stringify({ error: "unserializable", detail: String(error) }, null, 2);
      }
    }

    function text(value) {
      return String(value ?? "");
    }

    function compact(value, fallback = "none") {
      const raw = text(value).trim();
      return raw || fallback;
    }

    function safeObject(value) {
      return value && typeof value === "object" && !Array.isArray(value) ? value : {};
    }

    function safeArray(value) {
      return Array.isArray(value) ? value : [];
    }

    function getInputValue(id) {
      const element = document.getElementById(id);
      if (!element || typeof element.value !== "string") return "";
      return element.value.trim();
    }

    function setEmptyState(target, message, isError = false) {
      if (!target) return;
      target.innerHTML = `<div class="empty${isError ? " error" : ""}">${escapeHtml(message)}</div>`;
    }

    function safeJsonResponse(response, fallback = {}) {
      return response.json().catch(() => fallback);
    }

    function formatBytes(value) {
      const bytes = Number(value || 0);
      if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
      if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${bytes} B`;
    }

    function statusClass(status) {
      const code = Number(status);
      if (code >= 200 && code < 300) return "ok";
      if (code >= 400) return "err";
      return "warn";
    }

    function cacheStatusLabel(status) {
      const labels = {
        hit: "cache hit",
        stored: "cached",
        miss_not_stored: "not cached",
        non_cacheable: "non-cacheable",
        cache_disabled: "cache off",
        bypass: "bypass",
        inflight_joined: "in-flight",
        error: "error",
        unknown: "unknown"
      };
      return labels[status] || compact(status, "unknown");
    }

    function cacheStatusClass(status) {
      if (status === "hit" || status === "stored") return "cached";
      if (status === "error") return "err";
      return "uncached";
    }

    function entryCacheClass(status) {
      if (status === "hit") return "cache-hit";
      if (status === "stored") return "cache-stored";
      if (status === "error") return "cache-error";
      return "non-cached";
    }

    function entryLabel(entry) {
      return compact(entry.model, "no model");
    }

    function setActiveView(view) {
      activeView = view;
      document.getElementById("browseView").classList.toggle("active", view === "browse");
      document.getElementById("recentView").classList.toggle("active", view === "recent");
      filtersEl.classList.toggle("hidden", view === "recent");
      entriesEl.classList.toggle("expanded", view === "recent");
      loadEntries();
    }

    async function loadStats() {
      try {
        const [cacheResponse, historyResponse] = await Promise.all([
          fetch("/__proxy/cache/stats"),
          fetch("/__proxy/history/stats")
        ]);
        const stats = cacheResponse.ok ? await safeJsonResponse(cacheResponse, {}) : {};
        const history = historyResponse.ok ? await safeJsonResponse(historyResponse, {}) : {};
        const historyDb = text(history.history_db);
        statsEl.innerHTML = `
          <div class="metric"><div class="metric-label">History</div><div class="metric-value">${escapeHtml(text(history.entries ?? 0))}</div></div>
          <div class="metric"><div class="metric-label">Cache Entries</div><div class="metric-value">${escapeHtml(text(stats.entries ?? 0))}</div></div>
          <div class="metric"><div class="metric-label">Hits</div><div class="metric-value">${escapeHtml(text(stats.hits ?? 0))}</div></div>
          <div class="metric"><div class="metric-label">History DB</div><div class="metric-value" title="${escapeHtml(historyDb)}">${escapeHtml(historyDb || "-")}</div></div>
        `;
      } catch (error) {
        statsEl.innerHTML = `<div class="empty error">Failed to load stats: ${escapeHtml(String(error))}</div>`;
      }
    }

    async function loadRuntimeStatus() {
      try {
        const response = await fetch("/__proxy/health");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const health = await safeJsonResponse(response, {});
        const activeCount = Number(health.active_proxy_call_count || 0);
        const activeCalls = safeArray(health.active_proxy_calls);
        const firstCall = activeCalls[0] || null;

        footerBrandEl.textContent = compact(health.brand_name, "Ollama Proxy");
        footerVersionEl.textContent = `v${compact(health.version, "unknown")}`;
        footerGithubEl.href = compact(health.github_url, "#");
        footerGithubEl.textContent = health.github_url ? "GitHub" : "GitHub link pending";
        activeDotEl.classList.toggle("busy", activeCount > 0);

        if (firstCall) {
          activeCallsEl.textContent = `Active calls: ${activeCount} - ${compact(firstCall.method, "unknown")} ${compact(firstCall.path, "unknown")} (${text(firstCall.elapsed_ms)} ms)`;
        } else {
          activeCallsEl.textContent = "Active calls: 0";
        }
      } catch (error) {
        activeCallsEl.textContent = `Active calls unavailable: ${error}`;
      }
    }

    async function loadEntries() {
      try {
        const params = new URLSearchParams();
        params.set("limit", activeView === "recent" ? "10" : "200");
        if (activeView === "browse") {
          for (const id of ["q", "path", "status", "cache_status", "project", "profile", "workflow", "trace_id"]) {
            const value = getInputValue(id);
            if (value) params.set(id, value);
          }
        }
        setEmptyState(entriesEl, `Loading ${activeView === "recent" ? "recent entries" : "cache entries"}...`);
        resultSummaryEl.textContent = activeView === "recent" ? "Loading recent activity..." : "Loading...";

        const response = await fetch(`/__proxy/history/entries?${params.toString()}`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await safeJsonResponse(response, { entries: [] });
        const entries = safeArray(data.entries);
        entriesEl.innerHTML = "";
        resultSummaryEl.textContent = activeView === "recent"
          ? `${entries.length} most recent entries`
          : `${entries.length} entries shown`;

        if (!entries.length) {
          setEmptyState(
            entriesEl,
            activeView === "recent"
              ? "No recent cache entries are available yet."
              : "No cache entries match the current filters."
          );
          return;
        }

        for (const rawEntry of entries) {
          const entry = safeObject(rawEntry);
          const button = document.createElement("button");
          button.type = "button";
          button.className = `entry ${entryCacheClass(entry.cache_status)}${entry.request_id === selectedKey ? " active" : ""}`;
          const workflow = safeObject(entry.workflow);
          const routing = safeObject(entry.routing);
          button.innerHTML = `
            <div>
              <div class="entry-title">${escapeHtml(entryLabel(entry))}</div>
              <div class="entry-path">${escapeHtml(compact(entry.method, "unknown"))} ${escapeHtml(compact(entry.path, "unknown"))}</div>
            </div>
            <div class="pill ${statusClass(entry.status_code)}">${escapeHtml(text(entry.status_code))}</div>
            <div class="entry-meta">
              <span class="pill ${cacheStatusClass(entry.cache_status)}">${escapeHtml(cacheStatusLabel(entry.cache_status))}</span>
              <span class="pill dim mono">${escapeHtml(compact(entry.request_id_short, "n/a"))}</span>
              <span class="pill dim mono">${escapeHtml(compact(entry.cache_key_short, "no-cache-key"))}</span>
              <span class="pill">${escapeHtml(compact(workflow.project, "no project"))}</span>
              <span class="pill">${escapeHtml(compact(workflow.workflow, "no workflow"))}</span>
              <span class="pill route">${escapeHtml(compact(routing.rule, routing.enabled ? "default route" : "routing off"))}</span>
              <span class="pill dim">${escapeHtml(formatBytes(entry.response_bytes))}</span>
              <span class="pill dim">${escapeHtml(text(entry.elapsed_ms))} ms</span>
              <span class="pill dim">${escapeHtml(compact(entry.timestamp, "unknown"))}</span>
            </div>
          `;
          button.addEventListener("click", () => loadDetail(entry.request_id));
          entriesEl.appendChild(button);
        }
      } catch (error) {
        setEmptyState(entriesEl, `Failed to load entries: ${error}`, true);
        resultSummaryEl.textContent = "Unable to load entries";
      }
    }

    async function loadDetail(requestId) {
      try {
        selectedKey = requestId;
        activeTab = "request_body";
        setEmptyState(detailEl, "Loading detail...");
        document.querySelectorAll(".entry").forEach(el => el.classList.remove("active"));

        const response = await fetch(`/__proxy/history/entry/${encodeURIComponent(requestId)}`);
        if (!response.ok) {
          setEmptyState(detailEl, "Unable to load cache entry.", true);
          return;
        }

        selectedDetail = safeObject(await safeJsonResponse(response, {}));
        renderDetail();
        loadEntries();
      } catch (error) {
        setEmptyState(detailEl, `Unable to load cache entry: ${error}`, true);
      }
    }

    function renderDetail() {
      const item = safeObject(selectedDetail);
      const metadata = safeObject(item.metadata);
      const workflow = safeObject(metadata.workflow);
      const routing = safeObject(metadata.routing);
      const tabs = [
        ["request_body", "Request"],
        ["response_body", "Response"],
        ["request_headers", "Req Headers"],
        ["response_headers", "Headers"],
        ["query", "Query"],
        ["cache", "Cache"],
        ["metadata", "Metadata"]
      ];
      const content = item[activeTab];

      detailEl.innerHTML = `
        <div class="detail-head">
          <div class="detail-title-row">
            <div>
              <h2>${escapeHtml(compact(item.method, "unknown"))} ${escapeHtml(compact(item.path, "unknown"))}</h2>
              <div class="detail-sub">${escapeHtml(compact(item.request_id, "unknown"))}</div>
            </div>
            <div class="pill ${statusClass(item.status_code)}">${escapeHtml(text(item.status_code))}</div>
          </div>
          <div class="entry-meta">
            <span class="pill ${cacheStatusClass(item.cache_status)}">${escapeHtml(cacheStatusLabel(item.cache_status))}</span>
            <span class="pill">${escapeHtml(compact(workflow.project, "no project"))}</span>
            <span class="pill">${escapeHtml(compact(workflow.profile, "no profile"))}</span>
            <span class="pill">${escapeHtml(compact(workflow.workflow, "no workflow"))}</span>
            <span class="pill route">${escapeHtml(compact(routing.rule, routing.enabled ? "default route" : "routing off"))}</span>
          </div>
          <div class="kv" style="margin-top: 12px;">
            <div class="kv-item"><div class="kv-label">Model</div><div class="kv-value">${escapeHtml(compact(safeObject(item.request_body).model, "none"))}</div></div>
            <div class="kv-item"><div class="kv-label">Bytes</div><div class="kv-value">${escapeHtml(formatBytes(item.response_bytes))}</div></div>
            <div class="kv-item"><div class="kv-label">Cache Key</div><div class="kv-value">${escapeHtml(compact(item.cache_key, "none"))}</div></div>
            <div class="kv-item"><div class="kv-label">Latency</div><div class="kv-value">${escapeHtml(text(item.elapsed_ms))} ms</div></div>
            <div class="kv-item"><div class="kv-label">Content Type</div><div class="kv-value">${escapeHtml(compact(item.response_content_type, "none"))}</div></div>
            <div class="kv-item"><div class="kv-label">Trace</div><div class="kv-value">${escapeHtml(compact(workflow.trace_id, "none"))}</div></div>
            <div class="kv-item"><div class="kv-label">Step</div><div class="kv-value">${escapeHtml(compact(workflow.step, "none"))}</div></div>
            <div class="kv-item"><div class="kv-label">Timestamp</div><div class="kv-value">${escapeHtml(compact(item.timestamp, "unknown"))}</div></div>
          </div>
        </div>
        <div class="tabs">
          ${tabs.map(([id, label]) => `<button type="button" class="tab ${activeTab === id ? "active" : ""}" data-tab="${id}">${label}</button>`).join("")}
        </div>
        <div class="payload">
          <div class="payload-toolbar">
            <button class="secondary" type="button" id="copyInlineJson">Copy JSON</button>
            <button type="button" id="openJsonViewer">Open Viewer</button>
          </div>
          <pre>${escapeHtml(jsonBlock(content))}</pre>
        </div>
      `;

      detailEl.querySelectorAll(".tab").forEach(tab => {
        tab.addEventListener("click", () => {
          activeTab = tab.dataset.tab;
          renderDetail();
        });
      });
      document.getElementById("openJsonViewer")?.addEventListener("click", () => {
        openJsonViewer(activeTab, content);
      });
      document.getElementById("copyInlineJson")?.addEventListener("click", () => {
        copyJson(content);
      });
    }

    function openJsonViewer(label, value) {
      const safeLabel = compact(label, "json").replaceAll("_", " ");
      jsonModalTitleEl.textContent = `${safeLabel} - ${compact(safeObject(selectedDetail).cache_key, "")}`;
      jsonModalContentEl.textContent = jsonBlock(value);
      jsonModalEl.classList.add("open");
    }

    function closeJsonViewer() {
      jsonModalEl.classList.remove("open");
    }

    async function copyJson(value) {
      try {
        await copyText(jsonBlock(value));
      } catch (error) {
        console.error("Copy failed", error);
      }
    }

    async function copyText(content) {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(content);
        return;
      }

      const textarea = document.createElement("textarea");
      textarea.value = content;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    document.getElementById("filters").addEventListener("submit", event => {
      event.preventDefault();
      activeView = "browse";
      document.getElementById("browseView").classList.add("active");
      document.getElementById("recentView").classList.remove("active");
      filtersEl.classList.remove("hidden");
      entriesEl.classList.remove("expanded");
      loadEntries();
    });
    themeToggleEl.addEventListener("click", () => {
      const current = document.documentElement.dataset.theme || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    });
    document.getElementById("browseView").addEventListener("click", () => setActiveView("browse"));
    document.getElementById("recentView").addEventListener("click", () => setActiveView("recent"));
    document.getElementById("clearFilters").addEventListener("click", () => {
      for (const id of ["q", "path", "status", "cache_status", "project", "profile", "workflow", "trace_id"]) {
        document.getElementById(id).value = "";
      }
      activeView = "browse";
      document.getElementById("browseView").classList.add("active");
      document.getElementById("recentView").classList.remove("active");
      filtersEl.classList.remove("hidden");
      entriesEl.classList.remove("expanded");
      loadEntries();
    });
    document.getElementById("refresh").addEventListener("click", () => {
      loadRuntimeStatus();
      loadStats();
      loadEntries();
      if (selectedKey) loadDetail(selectedKey);
    });
    document.getElementById("clearCache").addEventListener("click", async () => {
      const confirmed = window.confirm(
        "Delete all stored response cache entries? Request history will be kept."
      );
      if (!confirmed) return;

      const button = document.getElementById("clearCache");
      button.disabled = true;
      button.textContent = "Clearing...";
      try {
        const response = await fetch("/__proxy/cache/clear", { method: "POST" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        selectedKey = null;
        selectedDetail = null;
        detailEl.innerHTML = '<div class="empty">Cache cleared. Request history is still available in the list.</div>';
        await loadStats();
        await loadEntries();
      } catch (error) {
        detailEl.innerHTML = `<div class="empty error">Failed to clear cache: ${escapeHtml(String(error))}</div>`;
      } finally {
        button.disabled = false;
        button.textContent = "Clear Cache";
      }
    });
    document.getElementById("clearHistory").addEventListener("click", async () => {
      const confirmed = window.confirm(
        "Delete all stored request history entries? Cache entries will be kept."
      );
      if (!confirmed) return;

      const button = document.getElementById("clearHistory");
      button.disabled = true;
      button.textContent = "Deleting...";
      try {
        const response = await fetch("/__proxy/history/clear", { method: "POST" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        selectedKey = null;
        selectedDetail = null;
        detailEl.innerHTML = '<div class="empty">History deleted. Cache entries are still available in the list.</div>';
        await loadStats();
        await loadEntries();
      } catch (error) {
        detailEl.innerHTML = `<div class="empty error">Failed to delete history: ${escapeHtml(String(error))}</div>`;
      } finally {
        button.disabled = false;
        button.textContent = "Delete History";
      }
    });
    document.getElementById("closeJson").addEventListener("click", closeJsonViewer);
    document.getElementById("copyJson").addEventListener("click", () => {
      copyText(jsonModalContentEl.textContent || "");
    });
    jsonModalEl.addEventListener("click", event => {
      if (event.target === jsonModalEl) closeJsonViewer();
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape") closeJsonViewer();
    });

    applyTheme(getPreferredTheme());

    loadRuntimeStatus().catch(error => {
      activeCallsEl.textContent = `Active calls unavailable: ${error}`;
    });
    loadStats().catch(error => {
      statsEl.textContent = `Failed to load stats: ${error}`;
    });
    loadEntries().catch(error => {
      entriesEl.innerHTML = `<div class="empty error">Failed to load entries: ${escapeHtml(String(error))}</div>`;
    });
    setInterval(() => {
      loadRuntimeStatus().catch(() => {});
    }, 3000);
  </script>
</body>
</html>
        """
    )


@app.post("/__proxy/cache/clear")
async def cache_clear() -> JSONResponse:
    if CACHE_DB.exists():
        async with cache_lock:
            with sqlite3.connect(CACHE_DB) as conn:
                conn.execute("DELETE FROM ollama_response_cache")

    return JSONResponse(
        {
            "cache_mode": CACHE_MODE,
            "cache_db": str(CACHE_DB),
            "cleared": True,
        }
    )


@app.post("/__proxy/history/clear")
async def history_clear() -> JSONResponse:
    if HISTORY_ENABLED and HISTORY_DB.exists():
        async with history_lock:
            with sqlite3.connect(HISTORY_DB) as conn:
                conn.execute("DELETE FROM ollama_request_history")

    return JSONResponse(
        {
            "history_enabled": HISTORY_ENABLED,
            "history_db": str(HISTORY_DB),
            "cleared": True,
        }
    )


# =============================================================================
# Upstream + In-Flight De-Duplication Helpers
# =============================================================================

async def call_upstream(
    *,
    method: str,
    target_url: str,
    query_params: dict[str, Any],
    upstream_body: bytes,
    request_headers_raw: dict[str, str],
    upstream_name: str | None,
) -> dict[str, Any]:
    upstream_headers = filter_upstream_request_headers(request_headers_raw)
    upstream_auth_token = get_upstream_auth_token(upstream_name)
    if upstream_auth_token:
        upstream_headers["Authorization"] = f"Bearer {upstream_auth_token}"

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        upstream_response = await client.request(
            method=method,
            url=target_url,
            params=query_params,
            content=upstream_body,
            headers=upstream_headers,
        )

    return {
        "status_code": upstream_response.status_code,
        "response_content": upstream_response.content,
        "response_headers_raw": dict(upstream_response.headers),
        "response_content_type": upstream_response.headers.get("content-type"),
    }


async def call_upstream_validate_and_maybe_store(
    *,
    cache_key: str | None,
    method: str,
    proxy_path: str,
    target_url: str,
    query_params: dict[str, Any],
    request_body: Any,
    upstream_body: bytes,
    request_headers_raw: dict[str, str],
    upstream_name: str | None,
    is_cacheable: bool,
    metadata: dict[str, Any],
    task_started: float,
) -> dict[str, Any]:
    upstream_result = await call_upstream(
        method=method,
        target_url=target_url,
        query_params=query_params,
        upstream_body=upstream_body,
        request_headers_raw=request_headers_raw,
        upstream_name=upstream_name,
    )

    elapsed_ms_original = round((time.time() - task_started) * 1000, 2)

    response_body = parse_response_body_for_log(
        upstream_result["response_content"],
        upstream_result["response_content_type"],
    )

    cache_response_valid = False
    cache_skip_reason: str | None = None
    json_mode_detected = request_expects_json_response(request_body)

    if cache_is_enabled() and is_cacheable:
        cache_response_valid, cache_skip_reason = validate_response_before_cache(
            status_code=upstream_result["status_code"],
            request_body=request_body,
            response_body=response_body,
        )

    validation = {
        "response_valid_for_cache": cache_response_valid,
        "skip_reason": cache_skip_reason,
        "json_mode_detected": json_mode_detected,
    }

    should_store = (
        cache_is_enabled()
        and cache_can_write()
        and is_cacheable
        and cache_key is not None
        and cache_response_valid
        and (
            not CACHE_ONLY_SUCCESS
            or 200 <= upstream_result["status_code"] < 300
        )
    )

    stored = False

    if should_store:
        async with cache_lock:
            cache_set(
                cache_key=cache_key,
                method=method,
                path=proxy_path,
                query=query_params,
                request_body=request_body,
                status_code=upstream_result["status_code"],
                response_headers=filter_downstream_response_headers(
                    upstream_result["response_headers_raw"]
                ),
                response_content=upstream_result["response_content"],
                response_content_type=upstream_result["response_content_type"],
                elapsed_ms_original=elapsed_ms_original,
                metadata=metadata,
            )

        stored = True

    return {
        **upstream_result,
        "response_body": response_body,
        "validation": validation,
        "stored": stored,
        "skip_store_reason": cache_skip_reason,
        "elapsed_ms_original": elapsed_ms_original,
    }


async def get_or_create_inflight_task(
    *,
    cache_key: str,
    task_factory,
) -> tuple[asyncio.Task[dict[str, Any]], bool]:
    """Return a shared in-flight task for this cache key.

    The first caller creates the upstream task. Concurrent callers with the same
    key await that same task instead of starting duplicate Ollama calls.
    """

    if not INFLIGHT_DEDUP_ENABLED:
        return asyncio.create_task(task_factory()), False

    async with inflight_lock:
        existing = inflight_tasks.get(cache_key)

        if existing is not None and not existing.done():
            return existing, True

        task = asyncio.create_task(task_factory())
        inflight_tasks[cache_key] = task

        def cleanup(done_task: asyncio.Task) -> None:
            current = inflight_tasks.get(cache_key)
            if current is done_task:
                inflight_tasks.pop(cache_key, None)

        task.add_done_callback(cleanup)

        return task, False


# =============================================================================
# Main Proxy Route
# =============================================================================

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy(path: str, request: Request):
    request_id = str(uuid.uuid4())
    timestamp = now_iso()
    started = time.time()

    raw_body = await request.body()
    request_body = safe_parse_json(raw_body)

    method = request.method
    proxy_path = f"/{path}"

    request_headers_raw = dict(request.headers)
    request_headers = redact_headers(request_headers_raw)
    query_params = dict(request.query_params)

    normalized_request = normalize_request_metadata(
        method=method,
        path=proxy_path,
        request_body=request_body,
        request_headers=request_headers_raw,
    )
    routing_decision = select_routing_decision(normalized_request)
    routed_request_body = apply_routing_to_request_body(
        request_body=request_body,
        decision=routing_decision,
    )
    target_base_url = routing_decision.selected_upstream_base_url or OLLAMA_BASE_URL
    target_url = build_target_url(target_base_url, path)
    upstream_body = build_upstream_body(
        raw_body=raw_body,
        request_body=routed_request_body,
    )
    routing_info = {
        **asdict(routing_decision),
        "request": asdict(normalized_request),
        "config_path": ROUTING_CONFIG_PATH or None,
        "config_error": ROUTING_CONFIG.get("load_error"),
    }
    request_metadata = {
        "workflow": {
            "project": normalized_request.project,
            "profile": normalized_request.profile,
            "workflow": normalized_request.workflow,
            "trace_id": normalized_request.trace_id,
            "step": normalized_request.step,
        },
        "routing": routing_info,
    }

    is_cacheable = path_is_cacheable(proxy_path, method)
    cache_key: str | None = None
    cache_key_info: dict[str, Any] | None = None
    joined_inflight = False

    cache_info: dict[str, Any] = {
        "enabled": cache_is_enabled(),
        "mode": CACHE_MODE,
        "path_cacheable": is_cacheable,
        "hit": False,
        "stored": False,
        "cache_key": None,
        "routing": routing_info,
        "workflow": request_metadata["workflow"],
    }

    await register_active_call(
        request_id=request_id,
        method=method,
        path=proxy_path,
        model=get_request_model_name(routed_request_body),
        workflow=request_metadata["workflow"],
    )

    try:
        # ---------------------------------------------------------------------
        # Embedding bypass:
        # Do not cache and do not write readable logs for embedding traffic.
        # This prevents large/high-volume embedding payloads from polluting logs/cache.
        # ---------------------------------------------------------------------
        if should_bypass_logging_and_cache_for_embeddings(
            path=proxy_path,
            request_body=routed_request_body,
        ):
            return await forward_without_logging_or_cache(
                request_id=request_id,
                timestamp=timestamp,
                started=started,
                method=method,
                proxy_path=proxy_path,
                target_base_url=target_base_url,
                target_url=target_url,
                query_params=query_params,
                raw_body=upstream_body,
                request_headers=request_headers_raw,
                request_headers_redacted=request_headers,
                request_body=routed_request_body,
                metadata=request_metadata,
                upstream_name=routing_decision.selected_upstream,
            )

        # ---------------------------------------------------------------------
        # Cache key construction
        # ---------------------------------------------------------------------
        if cache_is_enabled() and is_cacheable:
            cache_key, cache_key_info = build_cache_key(
                method=method,
                path=proxy_path,
                query=query_params,
                upstream_body=upstream_body,
                request_body=routed_request_body,
                request_headers=request_headers_raw,
            )
            cache_info["cache_key"] = cache_key
            cache_info["key_info"] = cache_key_info

        # ---------------------------------------------------------------------
        # Cache lookup
        # ---------------------------------------------------------------------
        if cache_is_enabled() and is_cacheable and cache_key is not None:
            if cache_can_read():
                async with cache_lock:
                    cached = cache_get(cache_key)

                if cached is not None:
                    elapsed_ms = round((time.time() - started) * 1000, 2)

                    response_headers = redact_headers(cached["response_headers"])
                    response_content_type = cached["response_content_type"]
                    response_body = parse_response_body_for_log(
                        cached["response_content"],
                        response_content_type,
                    )

                    cache_info.update(
                        {
                            "hit": True,
                            "stored": False,
                            "created_at": cached["created_at"],
                            "updated_at": cached["updated_at"],
                            "hit_count_before_this_request": cached["hit_count"],
                            "elapsed_ms_original": cached["elapsed_ms_original"],
                            "cached_metadata": cached["metadata"],
                        }
                    )

                    readable_entry = build_readable_entry(
                        request_id=request_id,
                        timestamp=timestamp,
                        method=method,
                        path=proxy_path,
                        query=query_params,
                        request_headers=request_headers,
                        request_body=routed_request_body,
                        status_code=cached["status_code"],
                        elapsed_ms=elapsed_ms,
                        response_headers=response_headers,
                        response_body=response_body,
                        cache=cache_info,
                        error=None,
                    )

                    await append_readable_log(readable_entry)
                    if should_record_history(proxy_path, method):
                        await append_history(
                            request_id=request_id,
                            timestamp=timestamp,
                            method=method,
                            path=proxy_path,
                            query=query_params,
                            request_headers=request_headers,
                            request_body=routed_request_body,
                            status_code=cached["status_code"],
                            response_headers=response_headers,
                            response_content=cached["response_content"],
                            response_content_type=response_content_type,
                            elapsed_ms=elapsed_ms,
                            cache_info=cache_info,
                            metadata=request_metadata,
                        )

                    return Response(
                        content=cached["response_content"],
                        status_code=cached["status_code"],
                        headers=filter_downstream_response_headers(
                            cached["response_headers"]
                        ),
                        media_type=response_content_type,
                    )

        # ---------------------------------------------------------------------
        # Upstream request with optional in-flight de-duplication
        # ---------------------------------------------------------------------
        async def task_factory() -> dict[str, Any]:
            return await call_upstream_validate_and_maybe_store(
                cache_key=cache_key,
                method=method,
                proxy_path=proxy_path,
                target_url=target_url,
                query_params=query_params,
                request_body=routed_request_body,
                upstream_body=upstream_body,
                request_headers_raw=request_headers_raw,
                upstream_name=routing_decision.selected_upstream,
                is_cacheable=is_cacheable,
                metadata=request_metadata,
                task_started=time.time(),
            )

        if cache_is_enabled() and is_cacheable and cache_key is not None:
            task, joined_inflight = await get_or_create_inflight_task(
                cache_key=cache_key,
                task_factory=task_factory,
            )
            upstream_result = await task
        else:
            upstream_result = await task_factory()

        elapsed_ms = round((time.time() - started) * 1000, 2)

        status_code = upstream_result["status_code"]
        response_content = upstream_result["response_content"]
        response_content_type = upstream_result["response_content_type"]
        response_headers_raw = upstream_result["response_headers_raw"]
        response_headers = redact_headers(response_headers_raw)
        response_body = upstream_result["response_body"]

        if cache_is_enabled() and is_cacheable:
            validation = upstream_result["validation"]

            cache_info.update(
                {
                    "hit": False,
                    # The in-flight owner performs the cache write. Joined
                    # requests report the in-flight result, not their own write.
                    "stored": upstream_result["stored"] and not joined_inflight,
                    "validation": validation,
                    "inflight": {
                        "enabled": INFLIGHT_DEDUP_ENABLED,
                        "joined_existing": joined_inflight,
                        "result_stored_by_owner": upstream_result["stored"],
                    },
                    "elapsed_ms_original": upstream_result["elapsed_ms_original"],
                }
            )

            if (
                cache_can_write()
                and not upstream_result["stored"]
                and upstream_result.get("skip_store_reason")
            ):
                cache_info["skip_store_reason"] = upstream_result["skip_store_reason"]

        # ---------------------------------------------------------------------
        # Readable log
        # ---------------------------------------------------------------------
        readable_entry = build_readable_entry(
            request_id=request_id,
            timestamp=timestamp,
            method=method,
            path=proxy_path,
            query=query_params,
            request_headers=request_headers,
            request_body=routed_request_body,
            status_code=status_code,
            elapsed_ms=elapsed_ms,
            response_headers=response_headers,
            response_body=response_body,
            cache=cache_info,
            error=None,
        )

        await append_readable_log(readable_entry)
        if should_record_history(proxy_path, method):
            await append_history(
                request_id=request_id,
                timestamp=timestamp,
                method=method,
                path=proxy_path,
                query=query_params,
                request_headers=request_headers,
                request_body=routed_request_body,
                status_code=status_code,
                response_headers=response_headers,
                response_content=response_content,
                response_content_type=response_content_type,
                elapsed_ms=elapsed_ms,
                cache_info=cache_info,
                metadata=request_metadata,
            )

        return Response(
            content=response_content,
            status_code=status_code,
            headers=filter_downstream_response_headers(response_headers_raw),
            media_type=response_content_type,
        )

    except Exception as exc:
        elapsed_ms = round((time.time() - started) * 1000, 2)

        error_body = {
            "error": "Ollama proxy failed",
            "request_id": request_id,
            "detail": repr(exc),
        }

        if cache_is_enabled() and is_cacheable:
            cache_info["inflight"] = {
                "enabled": INFLIGHT_DEDUP_ENABLED,
                "joined_existing": joined_inflight,
            }

        readable_entry = build_readable_entry(
            request_id=request_id,
            timestamp=timestamp,
            method=method,
            path=proxy_path,
            query=query_params,
            request_headers=request_headers,
            request_body=routed_request_body,
            status_code=502,
            elapsed_ms=elapsed_ms,
            response_headers={},
            response_body=error_body,
            cache=cache_info,
            error=repr(exc),
        )

        await append_readable_log(readable_entry)
        if should_record_history(proxy_path, method):
            await append_history(
                request_id=request_id,
                timestamp=timestamp,
                method=method,
                path=proxy_path,
                query=query_params,
                request_headers=request_headers,
                request_body=routed_request_body,
                status_code=502,
                response_headers={},
                response_content=stable_json(error_body).encode("utf-8"),
                response_content_type="application/json",
                elapsed_ms=elapsed_ms,
                cache_info=cache_info,
                metadata=request_metadata,
                error=repr(exc),
            )

        return JSONResponse(
            status_code=502,
            content=error_body,
        )

    finally:
        await unregister_active_call(request_id)
