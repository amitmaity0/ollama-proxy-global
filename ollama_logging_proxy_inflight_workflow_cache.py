import asyncio
import hashlib
import json
import os
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

# =============================================================================
# Configuration
# =============================================================================

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

LOG_DIR = Path(os.getenv("OLLAMA_LOG_DIR", "./logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

READABLE_LOG_FILE = LOG_DIR / "ollama_readable.log"

CACHE_DB = Path(
    os.getenv(
        "OLLAMA_PROXY_CACHE_DB",
        str(LOG_DIR / "ollama_response_cache.sqlite3"),
    )
)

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

log_lock = asyncio.Lock()
cache_lock = asyncio.Lock()
inflight_lock = asyncio.Lock()
inflight_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}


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
    reasons: list[str]
    applied: bool


def load_routing_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        "enabled": False,
        "default_model": None,
        "rules": [],
    }

    if ROUTING_CONFIG_JSON:
        try:
            loaded = json.loads(ROUTING_CONFIG_JSON)
            if isinstance(loaded, dict):
                return {**config, **loaded}
        except Exception:
            return {
                **config,
                "load_error": "invalid_OLLAMA_PROXY_ROUTING_CONFIG_JSON",
            }

    if ROUTING_CONFIG_PATH:
        try:
            loaded = json.loads(Path(ROUTING_CONFIG_PATH).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {**config, **loaded}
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

    return config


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
    if not routing_is_enabled():
        return RoutingDecision(
            enabled=False,
            rule=None,
            profile=normalized.profile,
            original_model=normalized.requested_model,
            selected_model=normalized.requested_model,
            reasons=[],
            applied=False,
        )

    rules = get_effective_routing_rules(normalized.profile)

    for index, rule in enumerate(rules):
        matched, reasons = _rule_matches(rule=rule, normalized=normalized)
        if not matched:
            continue

        selected_model = rule.get("model")
        if selected_model is None and isinstance(rule.get("action"), dict):
            selected_model = rule["action"].get("model")

        selected_model_str = (
            str(selected_model).strip()
            if selected_model is not None and str(selected_model).strip()
            else normalized.requested_model
        )

        rule_name = str(rule.get("name") or f"rule_{index}")
        return RoutingDecision(
            enabled=True,
            rule=rule_name,
            profile=normalized.profile,
            original_model=normalized.requested_model,
            selected_model=selected_model_str,
            reasons=reasons or [f"matched_rule={rule_name}"],
            applied=selected_model_str != normalized.requested_model,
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
    method: str,
    target_url: str,
    query_params: dict[str, Any],
    raw_body: bytes,
    request_headers: dict[str, str],
) -> Response:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            upstream_response = await client.request(
                method=method,
                url=target_url,
                params=query_params,
                content=raw_body,
                headers=filter_upstream_request_headers(request_headers),
            )

        response_content_type = upstream_response.headers.get("content-type")

        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            headers=filter_downstream_response_headers(dict(upstream_response.headers)),
            media_type=response_content_type,
        )

    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={
                "error": "Ollama proxy failed during bypass forwarding",
                "detail": repr(exc),
                "ollama_base_url": OLLAMA_BASE_URL,
                "target_url": target_url,
                "hint": (
                    "Check OLLAMA_BASE_URL. If proxy and Ollama are on the same "
                    "machine, use http://127.0.0.1:11434. Also check for typos "
                    "such as m4.lcoal instead of m4.local."
                ),
            },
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


@app.get("/__proxy/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "ollama_base_url": OLLAMA_BASE_URL,
            "cache_mode": CACHE_MODE,
            "cache_enabled": cache_is_enabled(),
            "cache_db": str(CACHE_DB),
            "log_file": str(READABLE_LOG_FILE),
            "bypass_embedding_calls": BYPASS_EMBEDDING_CALLS,
            "embedding_path_prefixes": list(EMBEDDING_PATH_PREFIXES),
            "embedding_model_patterns": list(EMBEDDING_MODEL_PATTERNS),
            "cache_key_strategy": CACHE_KEY_STRATEGY,
            "workflow_cache_key_header": WORKFLOW_CACHE_KEY_HEADER,
            "inflight_dedup_enabled": INFLIGHT_DEDUP_ENABLED,
            "inflight_request_count": len(inflight_tasks),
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
      --bg: #f6f7f9;
      --panel: #ffffff;
      --line: #d7dce2;
      --text: #1e252d;
      --muted: #64707d;
      --accent: #0b6bcb;
      --accent-soft: #e7f1fd;
      --danger: #b42318;
      --code: #111827;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 18px 24px 12px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    h1 {
      margin: 0 0 8px;
      font-size: 22px;
      font-weight: 650;
      letter-spacing: 0;
    }
    .meta {
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 13px;
    }
    main {
      display: grid;
      grid-template-columns: minmax(360px, 42%) minmax(0, 1fr);
      gap: 16px;
      padding: 16px 24px 24px;
      height: calc(100vh - 78px);
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      min-height: 0;
      overflow: hidden;
    }
    .filters {
      display: grid;
      grid-template-columns: minmax(0, 1fr) repeat(7, minmax(90px, 120px));
      gap: 8px;
      padding: 12px;
      border-bottom: 1px solid var(--line);
    }
    input, select, button {
      height: 34px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 10px;
      font: inherit;
      font-size: 13px;
      background: #fff;
      color: var(--text);
    }
    button {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
      cursor: pointer;
      font-weight: 600;
    }
    .list {
      height: calc(100% - 59px);
      overflow: auto;
    }
    .entry {
      width: 100%;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px 10px;
      padding: 11px 12px;
      border: 0;
      border-bottom: 1px solid var(--line);
      background: #fff;
      color: var(--text);
      text-align: left;
      cursor: pointer;
    }
    .entry:hover, .entry.active { background: var(--accent-soft); }
    .entry-title {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 650;
      font-size: 13px;
    }
    .pill {
      border-radius: 999px;
      padding: 2px 8px;
      background: #eef2f6;
      color: var(--muted);
      font-size: 12px;
      align-self: start;
    }
    .entry-sub {
      grid-column: 1 / -1;
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
    }
    .detail {
      height: 100%;
      overflow: auto;
      padding: 14px;
    }
    .detail h2 {
      margin: 0 0 10px;
      font-size: 18px;
      letter-spacing: 0;
    }
    .kv {
      display: grid;
      grid-template-columns: 130px minmax(0, 1fr);
      gap: 6px 12px;
      margin-bottom: 14px;
      font-size: 13px;
    }
    .kv div:nth-child(odd) { color: var(--muted); }
    .tabs {
      display: flex;
      gap: 6px;
      margin: 10px 0;
      border-bottom: 1px solid var(--line);
    }
    .tab {
      height: 32px;
      color: var(--text);
      background: transparent;
      border: 1px solid transparent;
      border-bottom: 0;
      border-radius: 6px 6px 0 0;
    }
    .tab.active {
      background: #fff;
      border-color: var(--line);
      color: var(--accent);
    }
    pre {
      margin: 0;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0f172a;
      color: #e5e7eb;
      overflow: auto;
      min-height: 320px;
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
    .error { color: var(--danger); }
    @media (max-width: 900px) {
      main {
        grid-template-columns: 1fr;
        height: auto;
      }
      .panel { min-height: 420px; }
      .filters { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Ollama Proxy Cache</h1>
    <div class="meta" id="stats">Loading cache stats...</div>
  </header>
  <main>
    <section class="panel">
      <form class="filters" id="filters">
        <input id="q" type="search" placeholder="Search key, path, request, response">
        <input id="path" type="text" placeholder="Path filter">
        <input id="status" type="number" placeholder="Status">
        <input id="project" type="text" placeholder="Project">
        <input id="profile" type="text" placeholder="Profile">
        <input id="workflow" type="text" placeholder="Workflow">
        <input id="trace_id" type="text" placeholder="Trace ID">
        <button type="submit">Search</button>
      </form>
      <div class="list" id="entries"></div>
    </section>
    <section class="panel">
      <div class="detail" id="detail">
        <div class="empty">Select a cache entry to review its request and response payloads.</div>
      </div>
    </section>
  </main>
  <script>
    const entriesEl = document.getElementById("entries");
    const detailEl = document.getElementById("detail");
    const statsEl = document.getElementById("stats");
    let selectedKey = null;
    let selectedDetail = null;
    let activeTab = "request_body";

    function jsonBlock(value) {
      return JSON.stringify(value, null, 2);
    }

    function text(value) {
      return String(value ?? "");
    }

    function entryLabel(entry) {
      const model = entry.model ? ` - ${entry.model}` : "";
      return `${entry.method} ${entry.path}${model}`;
    }

    async function loadStats() {
      const response = await fetch("/__proxy/cache/stats");
      const stats = await response.json();
      statsEl.textContent = `Mode: ${stats.cache_mode} | Entries: ${stats.entries} | Hits: ${stats.hits} | DB: ${stats.cache_db}`;
    }

    async function loadEntries() {
      const params = new URLSearchParams();
      params.set("limit", "200");
      for (const id of ["q", "path", "status", "project", "profile", "workflow", "trace_id"]) {
        const value = document.getElementById(id).value.trim();
        if (value) params.set(id, value);
      }

      entriesEl.innerHTML = '<div class="empty">Loading entries...</div>';
      const response = await fetch(`/__proxy/cache/entries?${params.toString()}`);
      const data = await response.json();
      entriesEl.innerHTML = "";

      if (!data.entries.length) {
        entriesEl.innerHTML = '<div class="empty">No cache entries match the current filters.</div>';
        return;
      }

      for (const entry of data.entries) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `entry${entry.cache_key === selectedKey ? " active" : ""}`;
        button.innerHTML = `
          <div class="entry-title">${escapeHtml(entryLabel(entry))}</div>
          <div class="pill">${escapeHtml(text(entry.status_code))}</div>
          <div class="entry-sub">
            <span>${escapeHtml(entry.cache_key_short)}</span>
            <span>${escapeHtml(text(entry.workflow?.project || "no-project"))}</span>
            <span>${escapeHtml(text(entry.workflow?.workflow || "no-workflow"))}</span>
            <span>${escapeHtml(text(entry.response_bytes))} bytes</span>
            <span>${escapeHtml(text(entry.hit_count))} hits</span>
            <span>${escapeHtml(entry.updated_at)}</span>
          </div>
        `;
        button.addEventListener("click", () => loadDetail(entry.cache_key));
        entriesEl.appendChild(button);
      }
    }

    async function loadDetail(cacheKey) {
      selectedKey = cacheKey;
      activeTab = "request_body";
      detailEl.innerHTML = '<div class="empty">Loading detail...</div>';
      document.querySelectorAll(".entry").forEach(el => el.classList.remove("active"));

      const response = await fetch(`/__proxy/cache/entry/${encodeURIComponent(cacheKey)}`);
      if (!response.ok) {
        detailEl.innerHTML = '<div class="empty error">Unable to load cache entry.</div>';
        return;
      }

      selectedDetail = await response.json();
      renderDetail();
      loadEntries();
    }

    function renderDetail() {
      const item = selectedDetail;
      const tabs = [
        ["request_body", "Request"],
        ["response_body", "Response"],
        ["response_headers", "Headers"],
        ["query", "Query"],
        ["metadata", "Metadata"]
      ];
      const content = item[activeTab];

      detailEl.innerHTML = `
        <h2>${escapeHtml(item.method)} ${escapeHtml(item.path)}</h2>
        <div class="kv">
          <div>Cache key</div><div>${escapeHtml(item.cache_key)}</div>
          <div>Status</div><div>${escapeHtml(text(item.status_code))}</div>
          <div>Content type</div><div>${escapeHtml(text(item.response_content_type))}</div>
          <div>Response bytes</div><div>${escapeHtml(text(item.response_bytes))}</div>
          <div>Hits</div><div>${escapeHtml(text(item.hit_count))}</div>
          <div>Original latency</div><div>${escapeHtml(text(item.elapsed_ms_original))} ms</div>
          <div>Created</div><div>${escapeHtml(item.created_at)}</div>
          <div>Updated</div><div>${escapeHtml(item.updated_at)}</div>
        </div>
        <div class="tabs">
          ${tabs.map(([id, label]) => `<button type="button" class="tab ${activeTab === id ? "active" : ""}" data-tab="${id}">${label}</button>`).join("")}
        </div>
        <pre>${escapeHtml(jsonBlock(content))}</pre>
      `;

      detailEl.querySelectorAll(".tab").forEach(tab => {
        tab.addEventListener("click", () => {
          activeTab = tab.dataset.tab;
          renderDetail();
        });
      });
    }

    function escapeHtml(value) {
      return value
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    document.getElementById("filters").addEventListener("submit", event => {
      event.preventDefault();
      loadEntries();
    });

    loadStats().catch(error => {
      statsEl.textContent = `Failed to load stats: ${error}`;
    });
    loadEntries().catch(error => {
      entriesEl.innerHTML = `<div class="empty error">Failed to load entries: ${escapeHtml(String(error))}</div>`;
    });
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
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        upstream_response = await client.request(
            method=method,
            url=target_url,
            params=query_params,
            content=upstream_body,
            headers=filter_upstream_request_headers(request_headers_raw),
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
    target_url = f"{OLLAMA_BASE_URL}/{path}"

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
                method=method,
                target_url=target_url,
                query_params=query_params,
                raw_body=upstream_body,
                request_headers=request_headers_raw,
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

        return JSONResponse(
            status_code=502,
            content=error_body,
        )
