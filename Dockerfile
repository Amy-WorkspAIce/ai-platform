# syntax=docker/dockerfile:1

ARG OLLAMA_VERSION=latest
ARG SEARXNG_COMMIT=f4822b3fc46726bb259d14c6332b702c76b98f82

FROM node:22-alpine AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

FROM node:22-bookworm-slim AS node

FROM python:3.12-slim AS slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    AMY_DATA_DIR=/data AMY_STATIC_DIR=/app/static AMY_BUNDLED_OLLAMA=false \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep curl ca-certificates procps \
      wget unzip xz-utils jq build-essential \
 && install -d -m 0755 /etc/apt/keyrings \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg -o /etc/apt/keyrings/githubcli.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli.gpg] https://cli.github.com/packages stable main" > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/* \
 && python -m venv /opt/venv
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
WORKDIR /app
COPY backend/ /app/backend/
RUN pip install --no-cache-dir /app/backend
COPY --from=frontend /src/dist /app/static
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 8484 8443
LABEL net.unraid.docker.icon="https://raw.githubusercontent.com/Amy-WorkspAIce/brand/main/logos/amy-workspaice-app-icon-512.png" net.unraid.docker.webui="http://[IP]:[PORT:8484]/"
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8484/health')"
ENTRYPOINT ["/entrypoint.sh"]

FROM ollama/ollama:${OLLAMA_VERSION} AS full
ARG SEARXNG_COMMIT
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    AMY_DATA_DIR=/data AMY_STATIC_DIR=/app/static AMY_BUNDLED_OLLAMA=true \
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS=/data/ollama/models \
    OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_CACHE_PATH=/data/cache/cuda CUDA_CACHE_MAXSIZE=4294967296 \
    AMY_BUNDLED_SEARXNG=true \
    SEARXNG_SETTINGS_PATH=/etc/amy/searxng.yml \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv git ripgrep curl ca-certificates procps \
      wget unzip xz-utils jq build-essential \
 && install -d -m 0755 /etc/apt/keyrings \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg -o /etc/apt/keyrings/githubcli.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli.gpg] https://cli.github.com/packages stable main" > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv
COPY docker/searxng.yml /etc/amy/searxng.yml
RUN git clone --filter=blob:none https://github.com/searxng/searxng.git /tmp/searxng \
 && git -C /tmp/searxng checkout "$SEARXNG_COMMIT" \
 && python3 -m venv /opt/searxng \
 && /opt/searxng/bin/pip install --no-cache-dir -U pip setuptools wheel \
 && /opt/searxng/bin/pip install --no-cache-dir \
      -r /tmp/searxng/requirements.txt -r /tmp/searxng/requirements-server.txt \
 && /opt/searxng/bin/pip install --no-cache-dir --no-build-isolation /tmp/searxng \
 && rm -rf /tmp/searxng
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
WORKDIR /app
COPY backend/ /app/backend/
RUN pip install --no-cache-dir /app/backend
COPY --from=frontend /src/dist /app/static
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 8484 8443
LABEL net.unraid.docker.icon="https://raw.githubusercontent.com/Amy-WorkspAIce/brand/main/logos/amy-workspaice-app-icon-512.png" net.unraid.docker.webui="http://[IP]:[PORT:8484]/"
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8484/health')"
ENTRYPOINT ["/entrypoint.sh"]
