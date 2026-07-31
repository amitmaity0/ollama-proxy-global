# Ollama Logging Proxy With Cache

Small FastAPI proxy for Ollama-compatible APIs. It forwards requests to a
configured upstream, writes readable request/response logs, optionally caches
model responses in SQLite, deduplicates identical in-flight cache misses, and
exposes a simple cache browser UI.

## Files

- `ollama_logging_proxy_inflight_workflow_cache.py` - FastAPI app and all proxy,
  cache, logging, and Web UI code.
- `run.sh` - local launcher that uses `venv/bin/uvicorn`.
- `venv/` - Python virtual environment used for running and testing this app.
- `logs/` - created at runtime. Contains `ollama_readable.log` and the SQLite
  cache database unless overridden by environment variables.

## Quick Start

Start Ollama separately on its normal port:

```sh
ollama serve
```

Start the proxy from this directory:

```sh
./run.sh
```

The default proxy URL is:

```text
http://127.0.0.1:11438
```

Point an Ollama-compatible client at that URL instead of the Ollama server. The
proxy forwards traffic to the default upstream, which uses `OLLAMA_BASE_URL`
and defaults in `run.sh` to:

```text
http://127.0.0.1:11434
```

## Web UI

Open the cache browser:

```text
http://127.0.0.1:11438/__proxy/cache/ui
```

The UI can:

- Show cache entry counts, cache mode, hit counts, and database location.
- Search cache key, path, query JSON, request payload, and response payload.
- Filter by exact path.
- Filter by status code.
- Review each cached request body, response body, response headers, and query.

The UI reads from the SQLite cache only. If no cacheable requests have been
stored yet, it will show an empty result list.

## Debug Endpoints

```sh
curl http://127.0.0.1:11438/__proxy/health
curl http://127.0.0.1:11438/__proxy/cache/stats
curl 'http://127.0.0.1:11438/__proxy/cache/entries?limit=50'
curl 'http://127.0.0.1:11438/__proxy/cache/entries?q=needle&path=/api/chat&status=200'
curl http://127.0.0.1:11438/__proxy/cache/entry/<cache_key>
curl -X POST http://127.0.0.1:11438/__proxy/cache/clear
curl -X POST http://127.0.0.1:11438/__proxy/history/clear
```

## Cache Modes

Set `OLLAMA_PROXY_CACHE_MODE`:

| Mode | Behavior |
| --- | --- |
| `off` | No response cache. Requests are still logged unless embedding bypass applies. |
| `read_write` | Read cache hits and store valid cache misses. |
| `read_only` | Read existing cache entries but do not write new ones. |
| `refresh` | Bypass old cache entries, call upstream, and overwrite valid entries. |

`run.sh` defaults to `read_write`.

## Cache Key Strategies

Set `OLLAMA_PROXY_CACHE_KEY_STRATEGY`:

| Strategy | Behavior |
| --- | --- |
| `exact` | Cache key uses method, path, query, and sanitized upstream request body. |
| `workflow` | Uses a workflow-level key when supplied, otherwise falls back to exact. |
| `hybrid` | Uses a workflow-level key when supplied, otherwise exact. |

Workflow keys can be sent with the configured header:

```text
x-ollama-proxy-workflow-cache-key: stable-key-for-this-workflow-step
```

Or in the request body:

```json
{
  "model": "qwen2.5-coder",
  "messages": [],
  "proxy_cache": {
    "workflow_cache_key": "stable-key-for-this-workflow-step"
  }
}
```

The `proxy_cache` block and workflow cache header are proxy-only controls and
are stripped before the upstream Ollama request.

## Model Routing

The proxy can optionally route requests to different models and upstreams before
forwarding them upstream. Routing is disabled unless a config is supplied and
the config has `"enabled": true`.

To enable routing:

```sh
cp routing.json.example routing.json
# Edit routing.json upstream URLs, api keys, and model names for your install.
export OLLAMA_PROXY_ROUTING_CONFIG="./routing.json"
./run.sh
```

You can also provide inline JSON:

```sh
export OLLAMA_PROXY_ROUTING_CONFIG_JSON='{"enabled":true,"rules":[]}'
```

Routing happens before embedding bypass, cache key construction, cache lookup,
and upstream forwarding. If a rule selects a different model, the request body
is rewritten before it is sent upstream. If a rule selects an upstream, the
proxy forwards to that named upstream and injects its `api_key` as a bearer
token. When `upstream` is omitted, the proxy uses the default upstream. If a
rule references an unknown upstream, the proxy logs a warning and falls back to
the default upstream instead of failing the request.

Rules can keep the old shape:

```json
{
  "name": "json-output",
  "when": {
    "json_mode": true
  },
  "model": "qwen2.5:7b"
}
```

Or use the new explicit action block:

```json
{
  "name": "qwen-coder",
  "when": {
    "requested_model": "openai/Qwen3-Coder-Next"
  },
  "action": {
    "upstream": "qwen-coder",
    "model": "openai/Qwen3-Coder-Next"
  }
}
```

Top-level `upstreams` entries define the default Ollama server plus any
OpenAI-compatible alternates:

```json
{
  "upstreams": {
    "default": { "base_url": "http://localhost:11434" },
    "qwen-coder": {
      "base_url": "http://localhost:6080/v1",
      "api_key": "dummy"
    }
  }
}
```

If you omit `upstream` on a rule that matches a normal Ollama model, the request
goes to the default upstream automatically.

Profiles let a project or workflow family carry its own default model and rules.
The active profile comes from `x-ollama-proxy-profile`; if no profile is set, the
proxy uses `x-ollama-proxy-project` as the profile name.

```json
{
  "enabled": true,
  "profiles": {
    "erp-codegen": {
      "default_model": "qwen2.5-coder:7b",
      "rules": [
        {
          "name": "erp-large-codegen",
          "when": {
            "min_prompt_chars": 30000
          },
          "model": "qwen2.5-coder:32b"
        }
      ]
    }
  }
}
```

Supported `when` fields:

| Field | Match |
| --- | --- |
| `method` or `methods` | HTTP method such as `POST`. |
| `path` | Exact proxy path such as `/api/chat`. |
| `path_prefix` or `path_prefixes` | Prefix match such as `/v1/chat`. |
| `requested_model` or `requested_models` | Model originally requested by the client. |
| `request_style` or `request_styles` | `openai`, `ollama`, `chat`, or `unknown`. |
| `project` or `projects` | Project metadata supplied with the request. |
| `profile` or `profiles` | Routing profile supplied or inferred from project. |
| `workflow` or `workflows` | Workflow name supplied with the request. |
| `trace_id` or `trace_ids` | Workflow trace/run id. |
| `step` or `steps` | Workflow step name. |
| `json_mode` | Whether JSON response mode was detected. |
| `embedding` | Whether the request looks like an embedding request. |
| `workflow_cache_key_present` | Whether a workflow cache key was supplied. |
| `min_prompt_chars` | Minimum estimated prompt character count. |
| `max_prompt_chars` | Maximum estimated prompt character count. |

The first matching rule wins. A rule can set the model either as `"model"` or as
`"action": {"model": "..."}`. It can also set `upstream` in the same way.
If no rule matches, `default_model` is used when set. Routing decisions are
included in the readable log under cache metadata and reported in
`/__proxy/health`.

## Workflow Metadata

Use workflow metadata to make LLM calls inspectable and repeatable across future
projects. Metadata can be supplied by headers:

```text
x-ollama-proxy-project: erp-codegen
x-ollama-proxy-profile: erp-codegen
x-ollama-proxy-workflow: invoice-remediation
x-ollama-proxy-trace-id: run-2026-06-28-001
x-ollama-proxy-step: draft-fix
```

Or through the `proxy_cache` block when headers are not convenient:

```json
{
  "model": "auto",
  "messages": [],
  "proxy_cache": {
    "project": "rag-review",
    "profile": "rag-review",
    "workflow": "policy-doc-review",
    "trace_id": "review-001",
    "step": "findings",
    "workflow_cache_key": "policy-doc-review-findings-v1"
  }
}
```

These values are proxy-only controls. They are stripped before forwarding to
Ollama, but are stored in cache metadata and shown in the cache browser. The
cache entries API supports filters:

```sh
curl 'http://127.0.0.1:11438/__proxy/cache/entries?project=erp-codegen&workflow=invoice-remediation'
curl 'http://127.0.0.1:11438/__proxy/cache/entries?profile=rag-review&trace_id=review-001'
```

## What Gets Cached

Only POST requests with paths matching `OLLAMA_PROXY_CACHE_PATH_PREFIXES` are
cacheable. The default prefixes are:

```text
/api/chat,/api/generate,/v1/chat/completions,/v1/completions
```

Before storing a response, the proxy validates that:

- HTTP status is 2xx.
- The parsed response body is JSON-shaped.
- The generated assistant text is non-empty.
- `finish_reason` or `done_reason` is not `length`.
- JSON-mode requests produce assistant text that parses as JSON.

This avoids caching truncated, malformed, empty, or failed model responses.

## Streaming Behavior

The proxy buffers upstream responses before returning them to the client. This
allows it to log and cache streaming NDJSON responses, but it means clients do
not receive tokens in real time. For workflow testing and reproducible local
runs, that tradeoff is intentional.

## Embedding Bypass

Embedding traffic is bypassed by default:

```sh
export OLLAMA_PROXY_BYPASS_EMBEDDINGS="1"
```

Bypassed embedding calls are forwarded directly. They are not cached and are not
written to the readable log. This keeps large embedding payloads from polluting
the log and cache.

The request history table is limited to model-related POST traffic, so browser
noise such as refresh probes and favicon requests does not pollute history.

## Environment Variables

Common settings:

| Variable | Default |
| --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` |
| `OLLAMA_LOG_DIR` | `./logs` |
| `OLLAMA_PROXY_CACHE_DB` | `$OLLAMA_LOG_DIR/ollama_response_cache.sqlite3` |
| `OLLAMA_PROXY_CACHE_MODE` | `off` in code, `read_write` in `run.sh` |
| `OLLAMA_PROXY_CACHE_PATH_PREFIXES` | `/api/chat,/api/generate,/v1/chat/completions,/v1/completions` |
| `OLLAMA_PROXY_CACHE_ONLY_SUCCESS` | `1` |
| `OLLAMA_PROXY_CACHE_KEY_STRATEGY` | `exact` in code, `hybrid` in `run.sh` |
| `OLLAMA_PROXY_WORKFLOW_CACHE_KEY_HEADER` | `x-ollama-proxy-workflow-cache-key` |
| `OLLAMA_PROXY_PROJECT_HEADER` | `x-ollama-proxy-project` |
| `OLLAMA_PROXY_PROFILE_HEADER` | `x-ollama-proxy-profile` |
| `OLLAMA_PROXY_WORKFLOW_HEADER` | `x-ollama-proxy-workflow` |
| `OLLAMA_PROXY_TRACE_ID_HEADER` | `x-ollama-proxy-trace-id` |
| `OLLAMA_PROXY_STEP_HEADER` | `x-ollama-proxy-step` |
| `OLLAMA_PROXY_INFLIGHT_DEDUP` | `1` |
| `OLLAMA_PROXY_LOG_BODY_MAX_CHARS` | `200000` |
| `OLLAMA_PROXY_BYPASS_EMBEDDINGS` | `1` |
| `OLLAMA_PROXY_EMBEDDING_PATH_PREFIXES` | `/api/embeddings,/api/embed,/v1/embeddings` |
| `OLLAMA_PROXY_EMBEDDING_MODEL_PATTERNS` | `embed,embedding,bge,nomic-embed,mxbai-embed,e5,snowflake-arctic-embed` |
| `OLLAMA_PROXY_CONNECT_TIMEOUT` | `10` |
| `OLLAMA_PROXY_READ_TIMEOUT` | `300` |
| `OLLAMA_PROXY_WRITE_TIMEOUT` | `60` |
| `OLLAMA_PROXY_POOL_TIMEOUT` | `10` |
| `OLLAMA_PROXY_ROUTING_CONFIG` | unset |
| `OLLAMA_PROXY_ROUTING_CONFIG_JSON` | unset |

When routing is enabled, the `upstreams.default.base_url` entry takes precedence
over `OLLAMA_BASE_URL` for the default upstream.

## Development Checks

Use the checked-in virtual environment:

```sh
venv/bin/python -m py_compile ollama_logging_proxy_inflight_workflow_cache.py
zsh -n run.sh
```

Minimal route smoke check:

```sh
venv/bin/python - <<'PY'
from fastapi.testclient import TestClient
import ollama_logging_proxy_inflight_workflow_cache as m

client = TestClient(m.app)
for path in ["/__proxy/health", "/__proxy/cache/stats", "/__proxy/cache/ui"]:
    response = client.get(path)
    print(path, response.status_code)
PY
```

## Operational Notes

- The app is intentionally single-file and local-first.
- SQLite writes are protected by an async lock inside this process.
- In-flight deduplication is process-local only. Multiple uvicorn workers would
  not share in-flight state.
- Model routing is process-local and loaded at startup. Restart the proxy after
  changing `routing.json`.
- The inline cache UI is null-safe and tolerates empty or missing values in
  stored entries and runtime API responses.
- The history clear action deletes all stored request-history rows and leaves the
  response cache intact.
- The readable log can contain prompts and model outputs. Treat `logs/` as
  sensitive data.
- The cache browser exposes stored request and response payloads. Do not expose
  the proxy debug routes on an untrusted network.
