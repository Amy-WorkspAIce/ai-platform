#!/bin/bash
# Container entrypoint.
#  - Creates a runtime user from PUID/PGID (Unraid defaults: 99/100) and drops root.
#  - Optionally starts the bundled Ollama server and SearXNG (web search).
#  - Runs the platform. If either process exits, the container exits so Docker restarts it.
set -euo pipefail

PUID="${PUID:-1000}"
PGID="${PGID:-1000}"
DATA="${AMY_DATA_DIR:-/data}"
PORT="${AMY_PORT:-8484}"
HTTPS_PORT="${AMY_HTTPS_PORT:-8443}"

mkdir -p "$DATA"

run_as() { "$@"; }
if [ "$(id -u)" = "0" ]; then
  getent group "$PGID" >/dev/null || groupadd -o -g "$PGID" amy
  getent passwd "$PUID" >/dev/null || useradd -o -u "$PUID" -g "$PGID" -d "$DATA" -s /usr/sbin/nologin amy
  chown "$PUID:$PGID" "$DATA"
  [ -d "$DATA/secrets" ] && chown -R "$PUID:$PGID" "$DATA/secrets"
  [ -d "$DATA/ollama" ] && chown "$PUID:$PGID" "$DATA/ollama"
  # Caches are rebuilt freely, so they can always be handed to the app. Folders and files
  # directly in $DATA made by root or an earlier PUID (a template change) are fixed too,
  # without walking their contents (models and workspaces can be huge).
  { mkdir -p "$DATA/cache" && chown -R "$PUID:$PGID" "$DATA/cache"; } || echo "[amy] couldn't take over $DATA/cache"
  find "$DATA" -mindepth 1 -maxdepth 1 ! -user "$PUID" -exec chown "$PUID:$PGID" {} + || true
  # Compiled GPU kernels; persisting them avoids a slow first run after every restart.
  if [ -n "${CUDA_CACHE_PATH:-}" ]; then
    mkdir -p "$CUDA_CACHE_PATH" && chown -R "$PUID:$PGID" "$CUDA_CACHE_PATH"
  fi
  export HOME="$DATA"
  run_as() { setpriv --reuid="$PUID" --regid="$PGID" --init-groups "$@"; }
fi

pids=()
if [ "${AMY_BUNDLED_OLLAMA:-false}" = "true" ] && command -v ollama >/dev/null; then
  mkdir -p "${OLLAMA_MODELS:-$DATA/ollama/models}"
  [ "$(id -u)" = "0" ] && chown -R "$PUID:$PGID" "$DATA/ollama"
  echo "[amy] starting bundled Ollama (models in ${OLLAMA_MODELS:-$DATA/ollama/models})"
  # Restart loop: Settings -> Context length saves $DATA/ollama/context_length and stops
  # Ollama, which comes back here with the new length (its API can't change it per request).
  default_ctx="${OLLAMA_CONTEXT_LENGTH:-16384}"
  (
    while true; do
      ctx="$(cat "$DATA/ollama/context_length" 2>/dev/null || true)"
      [[ "$ctx" =~ ^[0-9]+$ ]] || ctx="$default_ctx"
      echo "[amy] Ollama context length: $ctx"
      OLLAMA_CONTEXT_LENGTH="$ctx" run_as ollama serve || true
      echo "[amy] Ollama stopped; restarting in 1s"
      sleep 1
    done
  ) &
  ollama_loop=$!
fi

searxng_loop=""
ollama_loop="${ollama_loop:-}"
if [ "${AMY_BUNDLED_SEARXNG:-false}" = "true" ] && [ -x /opt/searxng/bin/granian ]; then
  # Per-install secret (SearXNG refuses to start with its default key).
  secret_file="$DATA/secrets/searxng_secret"
  mkdir -p "$DATA/secrets"
  [ -s "$secret_file" ] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$secret_file"
  chmod 600 "$secret_file"
  [ "$(id -u)" = "0" ] && chown -R "$PUID:$PGID" "$DATA/secrets"
  export SEARXNG_SECRET; SEARXNG_SECRET="$(cat "$secret_file")"
  echo "[amy] starting bundled SearXNG (web search) on 127.0.0.1:8888"
  # Restart loop: web search being down must not take the whole container down.
  (
    while true; do
      run_as /opt/searxng/bin/granian --interface wsgi --host 127.0.0.1 --port 8888 \
        --workers 1 --log-level warning searx.webapp:app || true
      echo "[amy] SearXNG exited; restarting in 5s"
      sleep 5
    done
  ) &
  searxng_loop=$!
fi

# HTTPS (browsers allow the microphone only on secure pages): a self-signed certificate made
# once, unless you've put your own cert.pem and key.pem in $DATA/secrets/tls. AMY_HTTPS_PORT=0
# turns it off.
export AMY_TLS_DIR="$DATA/secrets/tls"
if [ "$HTTPS_PORT" != "0" ] && [ ! -s "$AMY_TLS_DIR/cert.pem" ] && command -v openssl >/dev/null; then
  mkdir -p "$AMY_TLS_DIR"
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=Amy AI Platform" \
    -addext "subjectAltName=DNS:localhost,DNS:$(hostname),IP:127.0.0.1" \
    -keyout "$AMY_TLS_DIR/key.pem" -out "$AMY_TLS_DIR/cert.pem" >/dev/null 2>&1 \
    && chmod 600 "$AMY_TLS_DIR/key.pem" \
    && echo "[amy] made a self-signed HTTPS certificate in $AMY_TLS_DIR"
  if [ "$(id -u)" = "0" ]; then chown -R "$PUID:$PGID" "$DATA/secrets"; fi
fi

echo "[amy] starting AI Platform on :$PORT (HTTPS :$HTTPS_PORT)"
AMY_PORT="$PORT" AMY_HTTPS_PORT="$HTTPS_PORT" run_as python -m app.serve &
pids+=($!)

stop_all() {
  kill "${pids[@]}" 2>/dev/null || true
  if [ -n "$ollama_loop" ]; then
    kill "$ollama_loop" 2>/dev/null || true
    pkill -f "^ollama serve" 2>/dev/null || true
  fi
  if [ -n "$searxng_loop" ]; then
    kill "$searxng_loop" 2>/dev/null || true
    pkill -f "searx.webapp:app" 2>/dev/null || true
  fi
}
trap stop_all TERM INT
wait -n "${pids[@]}"
status=$?
stop_all
exit "$status"
