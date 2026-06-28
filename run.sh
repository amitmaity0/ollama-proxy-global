export OLLAMA_BASE_URL="http://127.0.0.1:11434"
export OLLAMA_LOG_DIR="./logs"

# Enable exact request/response cache
export OLLAMA_PROXY_CACHE_MODE="read_write"
export OLLAMA_PROXY_BYPASS_EMBEDDINGS="1"
export OLLAMA_PROXY_EMBEDDING_MODEL_PATTERNS="bge,embed,embedding,nomic-embed,mxbai-embed,e5"
export OLLAMA_PROXY_INFLIGHT_DEDUP="1"
export OLLAMA_PROXY_CACHE_KEY_STRATEGY="hybrid"
export OLLAMA_PROXY_WORKFLOW_CACHE_KEY_HEADER="x-ollama-proxy-workflow-cache-key"

# Optional model routing. Copy routing.json.example to routing.json, edit model
# names for your local Ollama install, then uncomment this line:
# export OLLAMA_PROXY_ROUTING_CONFIG="./routing.json"

venv/bin/uvicorn ollama_logging_proxy_inflight_workflow_cache:app --host 0.0.0.0 --port 11438


#| Mode         | Behavior                                 |
#| ------------ | ---------------------------------------- |
#| `off`        | No cache, only logging                   |
#| `read_write` | Use cache hit, store cache miss          |
#| `read_only`  | Use existing cache only, never write new |
#| `refresh`    | Always call Ollama, overwrite cache      |


# Recommended for your workflow testing:

# export OLLAMA_PROXY_CACHE_MODE="read_write"
# 
# For reproducible regression testing:
# 
# export OLLAMA_PROXY_CACHE_MODE="read_only"
# 
# For retesting after prompt/model changes:
# 
# export OLLAMA_PROXY_CACHE_MODE="refresh"
# Check Cache Stats
# curl http://127.0.0.1:11438/__proxy/cache/stats
# 
# Clear cache:
# 
# curl -X POST http://127.0.0.1:11438/__proxy/cache/clear
# Important Note For Aider / Streaming
# 
# Many coding tools use streaming. This proxy still works because it buffers the upstream response first, logs it, stores it, and returns it.
# 
# That means:
# 
# First request  = normal speed
# Repeat request = near-instant cached replay
# 
# For pure real-time token streaming, this proxy is not ideal because it waits for the full upstream response before returning. For workflow testing, that is usually acceptable and actually better for logging/caching.
