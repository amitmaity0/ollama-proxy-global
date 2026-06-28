# Agent Guide

This directory contains a small local Ollama proxy. Keep changes scoped to this
directory and use the local virtual environment for Python commands.

## Project Shape

- Main app: `ollama_logging_proxy_inflight_workflow_cache.py`
- Launcher: `run.sh`
- Runtime output: `logs/`
- Python environment: `venv/`

There is no package layout and no separate frontend build. The app is a
single-file FastAPI service with inline HTML/JS for the cache browser.

## Run And Test

Use `venv` explicitly:

```sh
venv/bin/python -m py_compile ollama_logging_proxy_inflight_workflow_cache.py
zsh -n run.sh
```

Smoke-test routes without starting a network server:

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

Starting `./run.sh` binds port `11438`. In sandboxed environments this may
require elevated permission.

## Design Constraints

- Keep the service local-first and dependency-light.
- Prefer editing the existing Python file over adding framework structure.
- Keep debug routes under `/__proxy/...` so they do not collide with forwarded
  Ollama API paths.
- Define explicit debug routes before the catch-all proxy route:
  `@app.api_route("/{path:path}", ...)`.
- Keep model routing as a pure policy layer: normalized metadata in, routing
  decision out. Do not mix routing rules into the main proxy handler.
- Do not forward proxy-only controls to Ollama. Current proxy-only controls
  include `proxy_cache` in JSON request bodies and all
  `x-ollama-proxy-*` metadata headers.
- Treat `logs/` and the cache database as sensitive because they may contain
  prompts, headers, and model outputs.

## Cache Behavior To Preserve

- Cache modes:
  - `off`: no cache.
  - `read_write`: read hits and store misses.
  - `read_only`: read only.
  - `refresh`: bypass old entries and overwrite valid responses.
- Cacheable paths default to chat/generate/completions endpoints.
- Embedding traffic is bypassed by default and should not be logged or cached.
- Exact cache keys should represent the sanitized upstream request, not
  proxy-only request metadata.
- Workflow cache keys must include the model in the final key payload to avoid
  reusing responses across models.
- Routing must run before cache key construction. If routing changes the model,
  the cache key must be based on the routed upstream body.
- Cache writes should pass response validation to avoid storing empty,
  truncated, invalid, or failed generations.
- In-flight deduplication is process-local and keyed by cache key.

## Routing Behavior To Preserve

- Routing is opt-in through `OLLAMA_PROXY_ROUTING_CONFIG` or
  `OLLAMA_PROXY_ROUTING_CONFIG_JSON`.
- `routing.json.example` should remain dependency-free JSON, not YAML.
- Supported rule conditions include method, path, path prefix, requested model,
  request style, project, profile, workflow, trace id, step, JSON mode,
  embedding detection, workflow cache-key presence, and prompt character
  thresholds.
- Profile rules should run before global rules. If no explicit profile is
  supplied, project acts as the profile name.
- First matching rule wins.
- The selected model should be logged with the original model, rule name, and
  reason codes.
- Do not add provider orchestration or retries directly into the proxy route.
  Add pure helpers first, then wire the decision into the transport path.

## Workflow Metadata To Preserve

- Supported headers:
  - `x-ollama-proxy-project`
  - `x-ollama-proxy-profile`
  - `x-ollama-proxy-workflow`
  - `x-ollama-proxy-trace-id`
  - `x-ollama-proxy-step`
- Equivalent body fallback lives under `proxy_cache`.
- Workflow metadata should be visible in readable logs, cache metadata, cache
  entry detail, and cache entry filters.
- Metadata is observability/routing context. Do not include it in upstream
  requests.

## UI Guidelines

The cache UI is inline HTML returned by `/__proxy/cache/ui`.

- Do not add npm, bundlers, or external CDN dependencies for this UI.
- Escape cache-derived values before inserting them with `innerHTML`.
- Keep the UI focused on cache inspection: list, search/filter, and detail tabs.
- Use the JSON endpoints for UI data:
  - `/__proxy/cache/stats`
  - `/__proxy/cache/entries`
  - `/__proxy/cache/entry/{cache_key}`

## Before Finishing Changes

Run:

```sh
venv/bin/python -m py_compile ollama_logging_proxy_inflight_workflow_cache.py
zsh -n run.sh
```

If routes changed, also run a `TestClient` smoke check. If behavior depends on a
live Ollama instance, say whether that live end-to-end check was run.
