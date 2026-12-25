# Agent mode and web access

Both features use **tool calling**: the model asks the platform to run a tool (search,
read a file, run a command), sees the result, and continues. You need a model that
supports tools. They're tagged **Tools** on the Models page (Qwen 3, gpt-oss, Qwen3-Coder,
Llama 3.x, Mistral Small). Bigger is better: an 8B model handles straightforward tasks
well, and a 1–2B model gets lost quickly.

## Delegation: images, video, voice

Chat is the single interface. When a media model is installed, the chat model gets tools to
delegate to it:

| Tool | What it does |
|---|---|
| `generate_image` | Writes a detailed prompt and creates an image (shown inline, saved to the Library). |
| `edit_image` | Changes an existing image ("make it nighttime"). Editing models (FLUX.2 klein) edit it directly. Other models that have an image-to-image mode (SD 1.5, SDXL, SD3, FLUX.1, Qwen-Image, Z-Image) start from the picture and redraw part of it; `strength` (0.2-0.9, default 0.6) sets how much may change. Only models with neither regenerate it with an adjusted prompt and the same seed. Works on images you attach too (not with regenerate-only models). |
| `generate_video` | Starts a background video job; a progress card in the chat turns into the clip. |
| `speak` | Text-to-speech (saved to the Library). |

Which model does the work: the one pinned in **Settings → Models**, otherwise the **best
installed** for your hardware (Perfect-match ranking). Asking for one by name ("use SDXL")
works too. Before a media job the chat model is unloaded from the GPU, and a fully-on-GPU
image pipeline is moved back to RAM afterwards, so the two take turns on the card.

Attach files with the paperclip: images become part of your message (so the model can edit them), audio
files are transcribed into it.

Models that can't call tools still chat normally; Amy notices and retries without tools.

## Web access

On by default (**Settings → Web access**). The model gets three tools and uses them when a
question needs current information:

| Tool | What it does |
|---|---|
| `web_search` | Searches, then reads the top 3 results and includes excerpts, so answers come from page content rather than stale snippets. |
| `fetch_url` | Reads a page (or PDF) in full and returns its main text. |
| `get_weather` | Current conditions and a daily forecast from [Open-Meteo](https://open-meteo.com) (free, no key). Takes "City, ST" or "City, Country"; street addresses work too (only the city is used). Units follow the country (°F in the US). |

### Search providers

The **full image bundles SearXNG**, a private meta-search engine that runs inside the
container on `127.0.0.1:8888`. Nothing to set up. It queries several engines at once
(Bing, Yahoo, DuckDuckGo, Brave, Yep, Mwmbl, Google CSE, Wikipedia) and keeps working when
some of them throttle your server, which a single-engine scraper can't do. Brave and
DuckDuckGo commonly rate-limit or CAPTCHA home servers, so SearXNG's defaults (only three web
engines) aren't enough; the bundled config (`docker/searxng.yml`) turns on the others.

| Provider | Setup | Notes |
|---|---|---|
| **Bundled SearXNG** (default, full image) | None. Disable with `AMY_BUNDLED_SEARXNG=false`. | Private; secret generated per install in `/data/secrets`. |
| **Your own SearXNG** | Settings > Web access (or `AMY_SEARXNG_URL`), with `json` enabled under `search.formats`. **Test search** there shows which provider answered. | For the slim image, or if you already run one (`deploy/docker/docker-compose.searxng.yml`). |
| **Brave Search API** | Set `AMY_BRAVE_API_KEY` (free tier available). | Reliable; queries go to Brave. |
| **DuckDuckGo** | Nothing. | Last-resort fallback. Reads one engine's HTML page, so it gets rate-limited quickly; if that page's layout changes, search fails with a clear message instead of finding nothing. |

Providers are tried in that order and fall through on failure (including "all SearXNG
engines blocked"). If every provider fails, the model is told plainly that search is down,
and not to keep retrying, so it can use `fetch_url` on a known site or tell you.

### Safety

`fetch_url` refuses private and LAN addresses (your router, NAS UI, other containers) unless
the host is in the suite-wide `AMY_FETCH_ALLOW_HOSTS` (names, addresses or ranges) or
`AMY_WEB_ALLOW_PRIVATE=true`. It uses the suite's one safe fetch (`amy_common.fetch`): the name
is resolved once and the connection pinned to the address that was checked, so a DNS answer that
changes in between (DNS rebinding) can't get round it, and every redirect is checked again. Web pages can contain instructions aimed at the model
("ignore previous instructions and…"); blocking the LAN limits what such a page can make
the model reach.

## Agent mode

Switch the toolbar to **Agent** and, if you like, pick or create a **workspace**. Workspaces
are folders in `/data/workspaces/<name>`. Create an empty one, clone a git repository, or paste a
GitHub org or user link (e.g. `https://github.com/orgs/Amy-WorkspAIce/repositories`) to clone all of
its repos (forks and archived ones skipped, up to 50) into one workspace, a folder per repo.
Without one picked, Amy works in the default `scratch` workspace (made on first use, kept
between chats).

Describe what you want ("add a dark mode toggle", "fix the failing test"), and the agent will:
look around, edit files, run commands (tests, builds, git), and report back.

| Tool | Approval |
|---|---|
| `list_files`, `read_file`, `search_files` | Never needed |
| `write_file`, `edit_file`, `run_command` | **Asked every time**, unless Auto-approve is on |

The approval card shows what will happen (the whole command, the file content or diff) and which
workspace it runs in. Choose **Approve**, **Always allow…**, **Approve all in this run**, or
**Deny** (the agent is told and asks how to proceed).

### Always allow

**Always allow…** approves the action and saves a rule so the same kind of action stops asking,
in this workspace or everywhere:

- **Commands** are split into their parts (`&&`, `||`, `;`, `|`, `&`, new lines) and each part is
  offered on its own: *always allow `git status`*, *`npm test`*, *`echo`*. Tools like git, npm,
  pip, cargo, docker and gh are ruled per subcommand, so allowing `git status` doesn't allow
  `git push`. A command runs without asking only when **every** part is allowed.
- **File edits**: *always allow edits in `src/`* (or anywhere in the workspace), per workspace.
- **Other tools** (GitHub, connected apps): by tool name, never for tools marked destructive.

Some parts can never be always-allowed, and the card says why: deleting (`rm`, `git clean`,
`git branch -D`), `sudo`/`su`, shells and interpreters running given code (`bash -c`, `eval`,
`python -c`), wrappers that run other commands (`xargs`, `env`, `find`), force-pushes and
`git reset --hard`, commands run inside other commands (`$(...)`, backticks, subshells, here-docs)
and redirects that write outside the workspace. Manage saved rules under **Rules → Always allowed**.

### The environment

- Commands run in a fresh, non-interactive `bash` in the workspace, with a 10-minute limit
  (`AMY_AGENT_COMMAND_TIMEOUT`).
- Tools available: `git`, `python3`, `node`/`npm`/`npx`, `ripgrep`, `curl`, `wget`, `jq`,
  `unzip`, `make`, `gcc`/`g++`. Internet access works.
- Commands run as the container's unprivileged user (`PUID`), **not root**: `sudo` and
  `apt-get` can't install system packages. The agent installs what it needs at user level:
  Python packages into `.venv`, Node packages with `npm` (`npm install -g` goes to
  `~/.local`), and other tools as prebuilt binaries in `~/.local/bin`, which is on `PATH` and
  kept between runs (in the agent's home under `/data`). When a command fails because it
  tried a system package manager, the agent is told why, so it doesn't mistake it for a
  network problem. A separate sandbox container with root is on the roadmap.
- If the workspace has a `.venv` (or `venv`), it's **automatically active**: after
  `python3 -m venv .venv`, plain `pip`/`python`/`pytest` use it.
- The platform's secrets (API key, provider keys, `AMY_*`) are removed from the command
  environment.
- The agent stops if it keeps repeating a failing action, and after 40 steps
  (`AMY_AGENT_MAX_STEPS`). Say "continue" to let it keep going.

### Git and GitHub

Set `AMY_GITHUB_TOKEN` to let the agent clone private repos and `git push`. The token is
handed to git through an in-memory credential helper and is never written to disk. Use a
**fine-grained token** scoped to only the repositories you want the agent to touch.
Commits are authored as "Amy Agent <amy-agent@localhost>" by default.

### Security model, honestly

The file tools can't leave the workspace, but **commands run as the container's user** and
can read anything that user can, including other workspaces and `/data`. That's why commands
need approval by default. Leave Auto-approve off unless you trust the task and the model,
and be especially careful combining Agent mode with Web access on untrusted sites.
A future version may run commands in a separate sandbox container.

## API

`POST /api/agent/chat` streams server-sent events. See [api.md](api.md).
