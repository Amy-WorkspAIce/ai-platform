# Notes for AI coding assistants

This is the **AI Platform** of Amy-WorkspAIce: a self-hosted AI service (OpenAI-compatible API
plus web UI) packaged as a single container, Unraid-first but portable.

- Read `docs/architecture.md` first.
- Backend: Python/FastAPI in `backend/app`. Frontend: React/Vite/TS in `frontend/src`.
- The platform **brokers** to model engines (Ollama, OpenAI-compatible); it never runs inference itself.
- Other suite apps are separate repos and integrate only via `/v1` (App → AI) and MCP connectors
  (AI → App, see `docs/connectors.md`). Don't embed docs/tasks/etc. features here.
- Every new setting: `AMY_*` in `app/config.py` + `docs/configuration.md` + the Unraid template if
  user-facing.
- Checks: `ruff check . && ruff format --check . && pytest` in `backend/`; `npm run build` in `frontend/`.
- Model catalog: `backend/app/catalog/catalog.json`. After adding models, run
  `python scripts/refresh_catalog_sizes.py --write` to verify tags and pull exact sizes from the
  Ollama registry. Image/audio families use engines marked `available: false` until those
  engines are implemented.
- Image/audio engines live in `backend/app/engines/`. Worker scripts (`*_worker.py`,
  `_worker_common.py`) run inside the engine's own venv: **stdlib only at import time**, never
  import from `app.*` there. Bump `EngineSpec.version` when changing an engine's packages.
- Agent/web tools: `backend/app/tools/`, loop in `backend/app/agent.py`. Any new mutating tool
  must set `mutating=True` (requires approval). Keep workspace path confinement and the secret
  scrubbing in `Workspace.env()` intact.
- Chat is the only creation UI: new media capabilities are tools in `app/tools/creative.py`
  (operations in `app/studio.py`, model choice in `app/delegation.py`), results returned as
  `attachments` and shown via `frontend/src/media.tsx`.
- Memory (`app/memory.py`) and context fitting (`app/context.py`) run inside `api/agent.py`.
  Never let memory store secrets (keep the `SECRET` filter), and keep extraction after
  `answer_done` so it never delays the reply.
- Brand: follow the brand book in https://github.com/Amy-WorkspAIce/brand. `frontend/src/brand/`
  (tokens.css, fonts) and `frontend/public/brand/` (logos) are vendored copies: don't edit them
  here; change the brand repo and re-copy. Style with brand tokens (`--night-*`, `--ink*`,
  `--magenta` for the one primary action, `--cyan` for anything Amy does), sharp corners,
  no gradients, no emoji in the UI (use `src/icons.tsx`). Name: `Amy-WorkspAIce`.
- License is AGPL-3.0; only add dependencies with compatible licenses.
- **No comments in code** (ADR-0018). Explain with clear names, and Python docstrings or JSDoc
  on declarations. A workaround, to-do or known limit goes on a card in the AMY backlog, never
  in a comment. Linter directives (`# noqa`, `# type: ignore`, `// @ts-expect-error`) are fine.
  CI enforces it: `python scripts/no_comments.py` (Python, YAML, TOML, shell, Dockerfiles) and
  `node ../scripts/no-comments.mjs` from `frontend/` (TS, JS, CSS, HTML).
- Scripts print UTF-8 (AMY-186): every Python script's entry point calls `utf8_output()` first, which reconfigures stdout and stderr to UTF-8 with `errors="replace"` (copy it from `scripts/no_comments.py`), so non-ASCII text can't crash on a Windows console or a pipe. Node scripts already write UTF-8.
