# API

Interactive docs (OpenAPI) are served at `/docs` on a running instance.

All endpoints except `/health` require `Authorization: Bearer <api key>`.

## Public

| Method | Path | Description |
|---|---|---|
| GET | `/health` | `{"status":"ok","version":"..."}`. For container health checks. |

## OpenAI-compatible (`/v1`)

| Method | Path | Description |
|---|---|---|
| GET | `/v1/models` | Models from every reachable provider, as `provider/model` IDs, with `capability` (`chat`, `embedding`, ...) and `tools` (whether the model can call tools, when known). |
| POST | `/v1/chat/completions` | Standard OpenAI chat request. Supports `stream: true` (SSE) and tool calling: your own `tools` reach the model and its `tool_calls` come back to you. Other providers get the request unchanged except `model`; Ollama models go to Ollama's own `/api/chat` (translated both ways) so each request carries the context length chosen in Settings (`options.num_ctx`, which Ollama's `/v1` ignores). Extension **`amy_tools: true`**: the model may use the platform's connected apps (Docs, Sheets, Slides, Tasks, GitHub...), run here with chat's approval rules. Nobody can approve over the API, so an action that changes something runs only if an "always allow" rule covers it; otherwise the model is told it wasn't done. The reply adds `amy_tool_calls: [{name, ok, allowed_by?, refused?}]`. Not combined with your own `tools` (400). Hub service accounts need the `apps` scope. |
| POST | `/v1/completions` | Plain text completion for older tools: `prompt` (and `suffix`) continued as written, `max_tokens`, `temperature`, `stop`, `stream`. Ollama models use `/api/generate` in raw mode (no chat template) with the chosen context length; other providers get the request unchanged except `model`. |
| POST | `/v1/embeddings` | Standard OpenAI embeddings request (`input`: a string or a list of up to 256, `dimensions`?). `model`: `"auto"` (the installed Ollama embedding model memory uses, e.g. `nomic-embed-text`), an installed Ollama embedding model (`ollama/bge-m3` or `bge-m3`), or another provider's model as `provider/model` (forwarded). 404 when there's no such model; 400 for a chat model. Brain uses it for search by meaning. |

| POST | `/v1/images/generations` | OpenAI-style image request: `model` (`image/<tag>`), `prompt`, `n`, `size`. Extensions: `negative_prompt`, `steps`, `guidance`, `seed`; `image_id` (a library picture) edits it, `strength` (0.05-1) says how much may change, and `mask` (a PNG as base64 or a data: URL, white or transparent where to change) or `mask_box` (`[x0, y0, x1, y1]` as fractions) changes only that part, keeping the rest pixel for pixel. Without `size`, an edit keeps the picture's shape. Returns `b64_json` images (plus `edited`, `masked`); they are also saved to the gallery. |
| POST | `/v1/images/edits` | OpenAI's edit call, multipart: `image`, optional `mask` (transparent where to change), `prompt`, `model`, `n`, `size`, `strength`. The picture is kept in the library. |
| GET | `/api/images/editors` | Installed image models and whether each can change just part of a picture (`inpaint`). |
| POST | `/v1/videos/generations` | `{"model": "image/<repo>", "prompt", "negative_prompt"?, "width"?, "height"?, "frames"?, "fps"?, "steps"?, "seed"?}` → `202 {"id"}`. Runs in the background; poll `/api/videos/jobs`. |
| POST | `/v1/audio/transcriptions` | Multipart upload: `file`, `model` (`audio/whisper-...`), optional `language`, `response_format` (`json`, `text`, `verbose_json`). |
| POST | `/v1/audio/speech` | `{"model": "audio/kokoro-82m", "input": "...", "voice": "af_heart", "speed": 1.0, "response_format": "wav"}`. Returns audio (`wav`, `flac` or `ogg`). `"model": "auto"` uses the speech model chosen on the Voices page; with no `voice`, that model speaks in the voice chosen there (other models use their own default). Up to 10,000 characters: long text is spoken a few sentences at a time and joined, so it never overloads the model. To start playing sooner, send one or two sentences per request and queue the clips, as the chat's Read aloud does. |

`/v1/models` lists chat and embedding models plus installed image/audio models. Each entry has
a `capability`: `chat`, `embedding`, `image`, `transcription` or `speech`.

## Management (`/api`)

| Method | Path | Description |
|---|---|---|
| GET | `/api/system` | Version and provider status. |
| GET | `/api/hardware` | Detected GPUs (VRAM), RAM, CPU count, free disk in `/data`. |
| GET | `/api/catalog` | Curated model catalog annotated with `fit`, `installed`, `needed_gb` per variant, plus `recommendations` per use case. |
| GET | `/api/catalog/models` | The whole model table in one response (one row per installable model: curated + Ollama library + top Hugging Face image/video/speech), annotated with `fit`, `installed`, `requires_token`, `downloads` (`downloads_scope`: `model`, or `family` where only per-family counts exist) and `limits` (`[{"kind": "content"|"open"|"license"|"quality", "text"}]`: what the model refuses or has no filter for, license restrictions, weak spots; curated rules matched by name, plus license and Hugging Face tags). Cached server-side; the UI fetches it once and filters/sorts locally. |
| GET | `/api/catalog/search?q=` | Search Hugging Face beyond the standard listing (GGUF chat models plus image/video/speech). Returns rows in the same shape. |
| GET | `/api/catalog/browse` | The same table filtered and sorted server-side, for API clients. Query: `category`, `q`, `sort` (`perfect`, `fit`, `size_asc`, `size_desc`, `name`, `popular`), `runnable`, `offset`, `limit`. |
| GET | `/api/settings` | Settings page data (Hugging Face status, search providers, default models, voice, version). |
| PUT/DELETE | `/api/settings/huggingface` | Save (`{"token"}`, validated with Hugging Face) or remove the Hugging Face token. |
| GET | `/api/models/installed` | Models installed in Ollama. |
| POST | `/api/models/pull` | `{"model": "qwen3:8b"}`, starts a background download (202). Accepts any Ollama tag or `hf.co/user/repo:quant`; for Hugging Face diffusers/whisper repos add `"engine": "image"` or `"audio"` (the download plan is worked out from the repo). |
| GET | `/api/models/pulls` | Progress of active and recent downloads (`status`, `completed`, `total`, `done`, `error`). |
| DELETE | `/api/models/{model}` | Deletes an installed model. |
| GET/POST | `/api/conversations` | List (pinned first, then most recent; archived chats left out, `?archived=true` lists only those) or create (`{"title", "model", "folder_id"?}`) saved chats. Each has `pinned` and `archived_at`. |
| GET | `/api/conversations/search?q=` | Your chats whose title or messages contain every word (archived ones too), newest first, each with `match`: a short snippet from the best message. |
| GET/PATCH/DELETE | `/api/conversations/{id}` | Fetch with messages; PATCH `{"title"?, "folder_id"?, "pinned"?, "archived"?}` renames, moves (`"folder_id": ""` removes it from its folder), pins or archives (pinning and archiving keep its place in time); delete. |
| POST | `/api/conversations/{id}/rewind` | `{"user_index": n}`: remove the chat's n-th user message (from 0) and everything after it; returns `{message}` (its text) so it can be sent again (**Resend**). |
| POST | `/api/conversations/{id}/fork` | `{"user_index": n}`: a new chat with this one up to the end of that message's turn (replies and tool steps included), same folder, model and settings (**New chat from here**). |
| GET | `/api/conversations/{id}/details` | The chat's Details panel: `memories` (what memory did in it, oldest first: `{id, action, text, memory_id, created_at, exists}`, `action` one of `remembered`, `updated`, `removed`, `failed`, `recalled`; `exists` is false once the fact is forgotten) and `subagents` (other models it handed work to: `{id, kind, model, task, status, result, started_at, finished_at}`, `kind` one of `ask`, `image`, `video`, `speech`; `status` one of `running`, `done`, `failed`, `stopped`). Agent chat streams the same rows live as `subagent` events. |
| PUT/DELETE | `/api/settings/github` | `{"token"}`: the GitHub token for the GitHub connected app and agent mode's git (checked against GitHub first; 409 when `AMY_GITHUB_TOKEN` sets it). `PUT /api/settings/github/enabled` `{enabled}` turns the app's tools on or off. `GET /api/settings` has `github: {token_set, username, scopes, source, enabled, tools}`. |
| PUT | `/api/settings/context` | `{"tokens": 32768}` (8k-256k) or `null` for the default: the context window chats use. Ollama gets it with every request, so it applies from the next message without a restart. `GET /api/settings` has `context: {tokens, chosen, default, choices, bundled_ollama, ollama, model_limits}`. |
| GET | `/api/connectors` | Connected apps (MCP servers) whose tools chat uses: `{id, name, url, enabled, source, has_key, server?, error?, tools?}`; `tools` is `[{name, description, changes}]` from the last check (`changes`: the tool may change things, so chat asks first). Keys are never returned. |
| PUT/DELETE | `/api/connectors/{id}` | Add or change a connector: `{"name"?, "url"?, "api_key"?, "enabled"?, "source"?: "user"|"hub"}` (`id`: lowercase letters, digits, dashes; a new one needs `url`, the MCP endpoint; `"api_key": ""` removes the key). The answer is the connector plus `created`: true when it was new. The hub registers each app it installs that serves MCP, and uses `created` to notice an app the AI Platform had lost. Chat offers the tools of enabled connectors as `<id>_<tool>`. |
| POST | `/api/connectors/{id}/test` | Ask the app for its tools now. |
| GET/POST | `/api/folders` | List chat folders or create one (`{"name"}`). |
| PATCH/DELETE | `/api/folders/{id}` | `{"name"?, "collapsed"?, "position"?, "instructions"?}` (`instructions`: text every chat in the folder follows, added to its system prompt); deleting a folder keeps its chats (they become unfiled). |
| GET | `/api/memory?q=` | Remembered facts plus `enabled`, `auto`, `embedding_model`, `categories`. With `q`, ranked by relevance (by meaning when an embedding model is installed). |
| POST | `/api/memory` | Add a fact: `{"text", "category"?}`. Text that looks like a secret is rejected. |
| PATCH/DELETE | `/api/memory/{id}` | Edit (`{"text"?, "category"?}`) or forget one fact. |
| DELETE | `/api/memory?confirm=true` | Forget everything. |
| PUT | `/api/memory/settings` | `{"enabled"?, "auto"?}`: use memory in chats; learn new facts automatically. |
| POST | `/api/conversations/{id}/messages` | Append `{"role", "content", "reasoning"?, "model"?}`. |
| GET | `/api/images` | Library: images (generated or uploaded). |
| POST | `/api/images/upload` | Add your own image (multipart `file`), e.g. for the chat to edit. |
| GET | `/api/audio` | Library: speech generated by chat (or `/v1/audio/speech` with `"save": true`). |
| GET/DELETE | `/api/audio/{id}` | Fetch the WAV, or delete it. |
| PUT | `/api/settings/search` | `{"searxng_url": "http://host:8888"|null}`: use your own SearXNG for web search (its JSON output must be on); `null` goes back to `AMY_SEARXNG_URL` or the built-in one. |
| POST | `/api/settings/search/test` | `{"query"?}`: one search the way chat does it: `{ok, provider, skipped, results: [{title, url}]}` or `{ok: false, error}`. |
| PUT | `/api/settings/models` | `{"capability": "chat"|"coding"|"image"|"video"|"speech"|"transcription", "model": "<id>"|null}`: pin a model, or `null` for best installed. `chat` and `coding` are what the chat box uses on Auto. |
| GET | `/api/rules?scope=` | Rules for `global`, `folder:<id>` or `workspace:<name>`: `{scope, rules, inherited, project}`. `inherited` is the global rules, each with `excluded` for this scope; `project` is the workspace's own rule files (AGENTS.md, CLAUDE.md, .cursorrules, .cursor/rules/, .amy/rules/). |
| POST | `/api/rules` | `{"name", "text", "scope"?, "applies"?}`; `applies` is `always`, `chat` or `agent`. |
| PATCH/DELETE | `/api/rules/{id}` | Edit (`{"name"?, "text"?, "applies"?, "enabled"?}`) or delete a rule. |
| PUT | `/api/rules/{id}/excluded` | `{"scope", "excluded"}`: switch a global rule off (or back on) for one folder or workspace. |
| PUT | `/api/settings/web` | `{"enabled": bool}`: allow web access in chats. |
| PUT | `/api/settings/voice` | `{"voice": "bm_george"|null}`: the default text-to-speech voice (used when a request names none). |
| GET/DELETE | `/api/images/{id}` | Fetch the PNG, or delete it. |
| GET | `/api/audio/voices?model=audio/kokoro-82m` | A text-to-speech model's voices: `voices` (built in), `details` (display `name`, plus whatever is known of `language`, `gender` (with `estimated` when worked out from pitch), `age`, `accent`, `region`, `style`, and `group`: the set a voice belongs to), `accepts` (`clone` and/or `design`: the kinds of custom voice it can use), `needs_text` (clones need a transcript) and `custom` (the user's voices it can speak in). |
| GET | `/api/voices` | Custom voices: `id` (`custom:<id>`, used as `voice` anywhere), `name`, `kind` (`clone` or `design`), `description`, `transcript`, `seconds`. |
| POST | `/api/voices` | Add one (multipart): `name`, `kind`; for `design` a `description`; for `clone` a WAV `file` (16-bit PCM, 3 to 60 s) and ideally its `transcript`. Without a transcript, the installed speech-to-text model writes one (`transcribed: true`). |
| POST | `/api/voices/from-speech` | `{"name", "model", "voice", "text"?}`: speak a sentence with an installed model's built-in voice and keep it as a sample (for models that only copy voices, such as Qwen3-TTS Base). |
| PATCH/DELETE | `/api/voices/{id}` | Rename, change the description or transcript (`""` clears it), or delete. Deleting the default voice resets the default. |
| GET | `/api/voices/{id}/sample` | A clone's WAV sample. |
| GET | `/api/voices/library` | The voice library: `voices`, ready-made samples (`id`, `name`, `collection`, `language`, `license`, `credit`, `preview` URL, the same labels as voice `details`, `installed`: the custom voice id once installed, and `runs_on`: the installed speech models that can speak it); `models`, the installed models that can speak library voices (`how`: `built_in`, `copies` or `copies_with_text`); and, when some voice has none, `suggested`: models to install, best for this machine first. |
| GET | `/api/voices/runners` | Where each of your voices can be used: `voices` (voice id -> `[{model, voice}]`, `voice` being the id to speak with on that model: your voice, or Kyutai TTS 1.6B's built-in copy of a library voice), `models` (installed models that can use voices beyond their own, with `kinds`, `needs_text`, `built_in`) and `suggested` (per kind, `clone` or `design`, that some voice can't be used for: models to install, best for this machine first). |
| POST | `/api/voices/library` | `{"id"}`: install a library sample as a custom voice (a clone, transcribed if a speech-to-text model is installed; its `credit` is kept). |
| GET | `/api/videos/jobs` | Video jobs with live progress (`phase`, `step`, `steps`, `status`, `error`). |
| GET | `/api/videos` | Video gallery. |
| GET/DELETE | `/api/videos/{id}` | Fetch the MP4, or delete it. |
| POST | `/api/agent/chat` | The chat endpoint (tools included). Body: `model` (`auto` picks the coding or chat model per message and sends a `model` event: `{"model", "purpose"}`), `message`, `conversation_id?`, `folder_id?` (for a new chat), `mode` (`chat` or `agent`), `web?` (omit to follow the setting; `false` disables), `workspace?`, `auto_approve`. Media tools are offered for installed models; `tool_result` events may carry `attachments` (`image` id, `video` job_id, `audio` id); `notice` events report fallbacks. Streams server-sent events: `start`, `text`, `reasoning`, `tool_call`, `tool_result`, `notice`, `answer_done` (reply complete), `memory` (`{"action": "remembered"|"updated"|"removed"|"failed", "text"}`, after the answer; it finishes even if the client disconnects), `error`, `done`. Saves the conversation, including tool calls. Long chats are condensed automatically (a `notice` says so). |
| POST | `/api/agent/runs/{run_id}/approve` | `{"call_id", "approve", "always", "rule"?, "scope"?}`: answer a pending approval. `rule` is the index of one of the call's `offers` (from its `tool_call` event, which also carries `risks`, `workspace` and `allowed_by`) to save as an "always allow" rule; `scope` is `workspace` (default) or `global`. |
| GET | `/api/approval-rules` | Saved "always allow" rules: `[{"id", "kind", "label", "scope", ...}]`. |
| DELETE | `/api/approval-rules/{id}` | Remove one. |
| GET | `/api/keys` | `{"main": {"source"}, "keys": [{"id", "name", "scope", "hint", "created_at", "last_used_at"}], "you"}`: extra API keys (never the keys themselves). |
| POST | `/api/keys` | `{"name", "scope": "openai"|"full"}`: make a key. Returns `{"key", "record"}`; the key is shown only here. `openai` keys only reach `/v1`. |
| DELETE | `/api/keys/{id}` | Revoke a key (400 for hub service accounts: remove those in the hub). |
| PUT | `/api/service-accounts/hub/{id}` | The hub only (main key): `{"name", "key_hash", "grants"}` adds or updates a read-only hub service account (`grants: {"chats": true}` adds conversations and memory). |
| DELETE | `/api/service-accounts/hub/{id}` | The hub only: remove one. |
| GET | `/api/providers` | Providers: `[{"name", "base_url", "key_set", "enabled", "source": "ollama"|"env"|"settings"}]`. |
| POST | `/api/providers` | `{"name", "base_url", "api_key"?, "skip_test"?}`: add one. Checked with `GET {base_url}/models` first unless `skip_test`; returns `{"providers", "test"}`. |
| PATCH | `/api/providers/{name}` | `{"base_url"?, "api_key"?, "clear_key"?, "enabled"?}`: change one added in Settings. |
| DELETE | `/api/providers/{name}` | Remove one added in Settings. |
| POST | `/api/providers/{name}/test` | `{"ok", "models"?, "sample"?, "error"?}`. |
| GET/POST | `/api/workspaces` | List workspaces (with git branch/changes) or create one: `{"name", "git_url"?}`. |
| DELETE | `/api/workspaces/{name}` | Delete a workspace and its files. |

Installing a catalog model that needs an engine (image, audio) also installs that engine
the first time: a virtualenv in `/data/engines/<engine>` with its Python packages (several
GB for the image engine because of PyTorch). Job status shows each phase. Hugging Face
speech models (`{"model": "<repo>", "engine": "audio"}`) install the speech runtime their
library needs (`tts-chatterbox`, `tts-xtts`...; see architecture.md).

GGUF repos on Hugging Face that are **gated** (`hf.co/<repo>:<quant>`) can't be pulled by
Ollama, which has no way to send a token. Amy downloads the file with your Hugging Face token
instead, hands it to Ollama (`/api/blobs`, `/api/create`) and deletes its copy. Quantizations
split into several files aren't supported.

After a download finishes, the platform loads the model once and generates a single
token. On some GPUs, the first run compiles CUDA kernels, which can take minutes. Doing
it during install means users don't wait on their first message. The status shows
"Optimizing for your GPU (first run only)" while this happens.

