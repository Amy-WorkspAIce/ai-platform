<img src="docs/brand/amy-workspaice-banner-github.svg" alt="Amy-WorkspAIce: the digital workspace of the future" width="100%">

# Amy-WorkspAIce AI Platform

A self-hosted, customizable AI platform. It runs models on your own GPU, serves
them through an **OpenAI-compatible API**, and includes a web chat UI.

It is the first app of **[Amy-WorkspAIce](https://github.com/Amy-WorkspAIce)** ([brand](https://github.com/Amy-WorkspAIce/brand)), an
open-source workplace suite (documents, spreadsheets, tasks, notes, code, chat, ...).
Each app is its own container. The AI Platform is the AI service your other apps
call, and it can act on those apps through their APIs.

> **Status: early development.** Working today: a ChatGPT-style chat with saved history,
> web access, an agent mode that edits code and runs commands, image generation,
> speech-to-text and text-to-speech, hardware-aware model discovery with one-click installs,
> a multi-provider OpenAI-compatible API, bundled Ollama with NVIDIA GPU support, and
> API-key auth. See [Roadmap](#roadmap).

## Features

- **Code and diagrams in replies (v0.31, AMY-187).** Code blocks are highlighted, and a
  ```` ```mermaid ```` block is drawn as a diagram once the reply has finished.
- **Accounts (v0.23).** Open it from Home or the Admin Dashboard and you're signed in as
  yourself: your own chats, folders, memories and library. Members chat (with web search,
  memory and the connected apps); admins also manage models, settings, keys, voices, rules
  and agent mode. When Amy uses Tasks, Docs, Sheets or Slides for you, she does it as you, so
  she only sees and changes what you can. Chats from before accounts belong to the owner.
- **Personas (v0.25).** Save assistants with their own name, instructions, model, voice and
  which tools they use ("Editor: blunt, no fluff, uses the writing model"), then pick one per
  chat. Everyone keeps their own; admins can share one with everyone.
- **Plugin hooks (v0.25).** Let other services hear about replies, memory changes and new
  media (signed webhooks), or add what they know before Amy answers (context hooks), without
  forking. See [Writing a plugin](docs/plugins.md).
- **One conversation does everything.** Ask in chat and Amy delegates: "generate a photo of
  a cabin in the snow" → an image appears; "make it nighttime" → it edits that image;
  "turn it into a short video" → a clip renders in the background; "read that aloud" → audio.
  Attach your own images to edit, or audio files to transcribe. It searches the web when a
  question needs current information. Everything created lands in your **Library**.
- **Change just one part of a picture.** In the Library, **Change part…** lets you paint over
  an area (the sky, a sign) and say what should be there; only that area is redrawn and the
  rest stays pixel for pixel. Amy does the same in chat for a region ("only the top half").
  Inpainting models (SDXL, SD 1.5, FLUX.1) and editing models (FLUX.2 [klein]) can do it.
- **Auto picks the model.** Leave the chat box on Auto and each message goes to the right
  model: coding questions and workspace tasks to your coding model, everything else to your
  chat model. Settings shows which ones it uses, and you can pin your own.
- **Rules**, like Cursor's: standing instructions for everywhere, one folder or one
  workspace ("when creating PRs, never force-push"). Folders and workspaces inherit the rules
  for everywhere and can switch any of them off. A rule can have Amy ask other models with
  the `ask_models` tool before answering, and a workspace's `AGENTS.md`, `CLAUDE.md` or
  `.cursor/rules/` are followed automatically.

- **One container, zero config.** Bundled [Ollama](https://ollama.com) with CUDA.
- **Every model, rated for your hardware.** Browse the whole Ollama library plus image,
  video and speech models from Hugging Face (hundreds of families), organized by purpose,
  each rated for your GPU ("Runs on GPU", "Partial GPU", "Too large"). Sort by
  **Perfect match**: the most capable models that still run well on your machine. Curated
  picks per use case sit on top; one click installs anything, including the engine it needs.
  Gated models work with your Hugging Face token (Settings). Click a column to sort, filter to
  models that fit on your GPU, and manage what's installed on the **Installed** tab. Each
  model lists its known **limits**: content it refuses (or has no filter for), what its
  license forbids, and known weak spots.
- **Chat list (v0.26).** Search every chat by title and message, pin chats to the top,
  archive instead of deleting, and give a folder **instructions** that every chat in it follows
  (a project folder). Every page has its own address (`/chat/<id>`, `/settings`, `/models`…),
  so refresh, back and links work, and confirmations are in-app dialogs, not browser pop-ups.
- **Project folders share files and memory (v0.36).** Attach text, markdown, code, PDF and
  image files to a folder (the paperclip on the folder): every chat in it can use them. Short
  text files are always in view; Amy reads longer ones and PDFs a page range at a time, and
  images also go to the Library so she can edit them. Facts learned in a folder's chats about
  the project stay with that folder and are recalled only there; facts about you in general
  still go to your general memory. With Brain, the folder is a project entry and what's learned
  about it is linked to it. Deleting a folder keeps its facts as general memory.
- **Thinking models get their own budget (v0.36).** Ollama counts a model's thinking against
  the reply's length limit, so a model that thinks first (gpt-oss, DeepSeek-R1, QwQ…) could
  spend all of it and answer nothing. Thinking now gets its own room on top, and models that
  can't switch thinking off are asked to think briefly, for every app that uses the platform.
- **ChatGPT-style chat** with saved conversations in collapsible folders (drag and drop),
  streaming, markdown, dictation (the mic button, with Whisper installed; browsers allow the
  microphone only over HTTPS or on localhost, so the container also serves HTTPS on port 8443)
  and read-aloud.
- **Reply details**: under each reply, the model, speed (tokens/s) and time; click for time
  to first token, thinking time, tokens in and out and tool calls. Token counts come from the
  model server (estimated, and marked so, when it doesn't report them).
- **Details panel** for each chat, hidden until you open it (the panel button at the top
  right): what memory learned in the chat and which facts it recalled from earlier ones (each
  with Forget), the thought process of reasoning models step by step with the tools used, and
  **sub-agents**, the other models Amy handed work to (models asked for their view, image,
  video and voice models) with their status, timing, task and answer.
- **Voices page**: browse and preview every installed speech model's voices and pick the one
  Amy speaks with; add **your own voices** (record or upload a short sample to copy a voice, or
  describe one in words: "a calm older man with a deep voice"); and install ready-made ones
  from the **voice library** (hundreds of free-to-use samples). Every model that can copy or
  design voices picks them up. Search, sort and filter voices by language, gender, age, accent,
  region, style and collection; voices nothing is known about show as "Uncategorized". Each
  library voice and each of your own voices says which of your models can speak it (with **Use
  with** to switch to it), and suggests models to install if none can. In chat, Amy can make a
  described voice for you (`create_voice`) and speak in any of your voices.
- **Reading aloud** (v0.35): **Read aloud** on a reply starts in a second or two and plays a few
  sentences at a time while the next ones are made; the speaker button next to the microphone
  reads every new reply aloud as it streams in. Long text of any length is spoken in
  sentence-sized chunks, so it no longer overloads the speech model.
- **Long-term memory**: Amy picks up facts about you as you chat ("🧠 Remembered: …"), even
  when you share them a few messages before asking it to remember, and brings the relevant
  ones into new conversations. It works with reasoning models too. The Memory page lets you search, edit,
  add and delete them, or switch memory off. Secrets are never stored.
- **Memory in Brain** (v0.24, with the Brain app installed): Brain becomes Amy's only long-term
  memory. Before each reply, what Brain knows about the message (people, projects, preferences,
  what's in Tasks) goes into Amy's instructions, with no tool call needed. After each reply, what
  she learned goes into the person's own brain. Each person's old Memory facts are moved into
  their brain once (the old table is kept as a backup). The Memory page then shows the latest
  Brain entries. Without Brain, Memory works as before.
- **Brain's questions in chat** (v0.27): when Brain has an open question that fits what you're
  talking about, Amy may ask it once at the end of a reply. If you answer, the answer goes to
  Brain and the question is closed.
- **Cleaner learning in Brain** (v0.29): Amy learns only from what you wrote, never from her
  own replies, so product specs, prices and summaries of the chat no longer end up in your
  brain. Facts about you are linked to you ("me"), and the people and pets you mention become
  their own entries linked to you (e.g. Lauren, family of you). When something you said leaves
  an obvious gap, Amy can add one question to Brain. A safety net drops anything about what the
  assistant said or about the chat itself, and tidies titles like "Arc Pro B70 (fact):".
- **Long chats just work**: old tool output is trimmed and the oldest messages are summarized
  automatically when a conversation outgrows the model's context window.
- **Web access**: the model can search the web through a built-in, private SearXNG
  (no setup; Brave or your own SearXNG optional) and read pages, citing its sources.
  Weather questions use [Open-Meteo](https://open-meteo.com) directly (free, no key).
- **Agent mode**: describe a feature and Amy works on it in a workspace (an empty folder
  or a cloned git repo; without one picked she uses a default **scratch** folder). It reads code, edits files and runs tests and builds, asking your
  approval before each change or command.
- **Image and video generation**: FLUX.2 klein, SDXL, Z-Image Turbo, SD 1.5, any diffusers
  model from Hugging Face; Wan 2.1 and LTX-Video for clips (rendered as background jobs).
  Galleries for both. Plus **audio**: transcription (Whisper) and text-to-speech: Kokoro, plus
  Hugging Face voice models that need their own library, each installed into its own
  environment the first time: Chatterbox, XTTS, F5-TTS and E2-TTS, Qwen3-TTS (CustomVoice,
  VoiceDesign, Base), OmniVoice, VoxCPM2, Supertonic, KittenTTS, Kyutai TTS, Pocket TTS,
  Parler-TTS, MeloTTS, Sopro, Soprano, Zonos, NeuTTS, OuteTTS, IndexTTS 2, VibeVoice Realtime,
  VieNeu-TTS, Sesame CSM, MMS and Bark. The engines
  these need (PyTorch/diffusers, faster-whisper, ONNX) install themselves into `/data` the
  first time you install such a model, so the base image stays lean.
- **OpenAI-compatible API** at `/v1`: chat, images, transcriptions and speech. Point any
  OpenAI SDK or app at it.
- **Bring any engine.** Bundled Ollama, an external Ollama, llama.cpp server, vLLM,
  LM Studio, or hosted APIs. Models from all of them appear in one list, as
  `provider/model`.
- **Secure by default.** API key required, auto-generated on first start.
- **Scopes for hub service accounts** (v0.21): every API route belongs to a scope
  (`status:read`, `models:write`, `chat`, `agent`, `memory:read`...; the list is in
  `amy-app.json` and `GET /api/scopes`). A bot the hub made only gets the scopes an admin
  ticked; keys, tokens, backups and service accounts are never open to one, and a refusal names
  the missing scope. Since v0.30 (AMY-129) only that list counts: an account the hub sends
  without scopes (an Admin Dashboard from before scopes) may do nothing until the hub is updated.
- **Runs anywhere.** Unraid template, Docker Compose, Docker Desktop (Windows/macOS), bare metal.

## Quick start

### Unraid

Install from Community Applications *(pending submission)*, or add the template
manually. See **[docs/install/unraid.md](docs/install/unraid.md)**.

### Docker (Linux, NVIDIA GPU)

```bash
docker run -d --name amy-ai-platform --gpus all \
  -p 8484:8484 -p 8443:8443 -v ./amy-data:/data \
  ghcr.io/amy-workspaice/ai-platform:latest

docker logs amy-ai-platform          # shows your API key
```

Then open **http://localhost:8484**, paste the key, and go to **Models** to install a
model that fits your hardware. No GPU? Leave out `--gpus all`. **https://localhost:8443**
is the same app over HTTPS (a self-signed certificate, so your browser warns once), which
browsers need before they'll let you use the microphone from another machine.

More options (compose, external Ollama, Windows/macOS):
[docs/install/docker.md](docs/install/docker.md) and [docs/install/other.md](docs/install/other.md).

### Use the API

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8484/v1", api_key="amy-...")
reply = client.chat.completions.create(
    model="ollama/llama3.2",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

## Image variants

| Tag | Contents | Use when |
|---|---|---|
| `latest` | Platform + bundled Ollama + CUDA runtime (large) | Plug-and-play, especially on Unraid |
| `slim` | Platform only (small) | You already run Ollama, vLLM, etc. elsewhere |

## Documentation

- [Architecture](docs/architecture.md)
- [Configuration reference](docs/configuration.md)
- [API](docs/api.md)
- [Agent mode and web access](docs/agent-and-web.md)
- [Connectors: how other apps plug in](docs/connectors.md)
- [Writing a plugin: connectors, event hooks, context hooks](docs/plugins.md)
- [Development](docs/development.md)

## Roadmap

- [x] OpenAI-compatible proxy over multiple providers
- [x] Web chat with streaming
- [x] Bundled Ollama + NVIDIA GPU, Unraid template
- [x] Hardware-aware model discovery, one-click install with progress, delete
- [x] Saved conversation history (sidebar chat list)
- [x] Image generation (diffusers) and audio (faster-whisper, Kokoro) engines, installed on demand
- [x] Speech runtimes: Chatterbox, XTTS, F5-TTS, Qwen3-TTS, MMS and Bark, each in its own venv; gated GGUF models imported into Ollama with your Hugging Face token
- [x] Custom voices (recorded samples and described voices); Qwen3-TTS VoiceDesign and Base, OmniVoice, VoxCPM2
- [x] Voices page and voice library; 13 more speech engines (Supertonic, KittenTTS, Kyutai, Pocket TTS, Parler-TTS, MeloTTS, Sopro, Soprano, Zonos, NeuTTS, OuteTTS, IndexTTS 2, VibeVoice Realtime, VieNeu); built-in HTTPS; voice filters
- [x] Web access (search + page reading) and agent mode with approvals
- [x] Open catalog (Ollama library + Hugging Face), Perfect-match sorting, Settings page with Hugging Face token
- [x] Video generation (Wan 2.1, LTX-Video, any diffusers video pipeline)
- [x] Chat as the single interface: delegates images, edits, video and speech to specialist models; Library for results
- [x] Chat folders, long-term memory (Memory page), automatic context management
- [x] Brand identity (dark-first theme, Orbit logo), Installed models tab, sortable model table with GPU-fit filter, weather tool
- [x] Auto model routing (chat vs coding defaults), Rules (everywhere, per folder, per workspace) with a model panel tool
- [ ] Image-to-video
- [ ] Sandbox container for agent commands
- [ ] Provider management in the UI
- [ ] Multiple API keys and users
- [x] Personas and plugin hooks
- [ ] Customization: themes
- [ ] Connectors: use other Amy-WorkspAIce apps (and any MCP server) as tools
- [x] Embeddings API (`/v1/embeddings`, v0.27)
- [ ] RAG

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[AGPL-3.0-or-later](LICENSE). You may self-host, modify, and redistribute it. If you
offer a modified version to users over a network, you must publish your changes.
