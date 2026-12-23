
const KEY_STORAGE = "amy.apiKey";

function storageGet(key: string): string {
  try {
    return localStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

function storageSet(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {}
}

export const getApiKey = () => storageGet(KEY_STORAGE);
export const setApiKey = (key: string) => storageSet(KEY_STORAGE, key);
/** The hub's Open button (or Home) signs you in after "#" (the part of a URL browsers never
 * send to the server): "amy-id=" a short-lived token naming you, exchanged here for a session,
 * or "amy-key=" the app's key (older hubs). Cleaned out of the address bar either way.
 * Returns an error to show, or "". */
export async function takeKeyFromUrl(): Promise<string> {
  const hash = window.location.hash;
  const id = hash.match(/amy-id=([^&]+)/);
  const key = hash.match(/amy-key=([^&]+)/);
  if (!id && !key) return "";
  history.replaceState(null, "", window.location.pathname + window.location.search);
  if (key) {
    setApiKey(decodeURIComponent(key[1]));
    return "";
  }
  try {
    const resp = await fetch("/api/auth/hub", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token: decodeURIComponent(id![1]) }),
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) return `Couldn't sign you in: ${body.detail ?? resp.statusText}. Open it again from Home.`;
    setApiKey(body.session);
    return "";
  } catch {
    return "Couldn't sign you in. Open it again from Home.";
  }
}

export const getPref = (name: string) => storageGet(`amy.${name}`);
export const setPref = (name: string, value: string) => storageSet(`amy.${name}`, value);

export class AuthError extends Error {}

export class Api {
  constructor(private key: string) {}

  private async raw(path: string, init: RequestInit = {}): Promise<Response> {
    const isForm = init.body instanceof FormData;
    const resp = await fetch(path, {
      ...init,
      headers: {
        Authorization: `Bearer ${this.key}`,
        ...(isForm ? {} : { "Content-Type": "application/json" }),
        ...init.headers,
      },
    });
    if (resp.status === 401) throw new AuthError("Invalid API key");
    if (!resp.ok) {
      let detail = await resp.text();
      try {
        detail = JSON.parse(detail).detail ?? detail;
      } catch {}
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return resp;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const resp = await this.raw(path, init);
    return (resp.status === 204 ? undefined : await resp.json()) as T;
  }

  async listModels(): Promise<ModelInfo[]> {
    const body = await this.request<{ data: ModelInfo[] }>("/v1/models");
    return body.data;
  }

  whoAmI = () => this.request<{ accounts: boolean; me: { username: string; admin: boolean } | null }>("/api/system");
  signOut = () => this.raw("/api/auth/sign-out", { method: "POST" }).catch(() => undefined);
  conversations = () => this.request<Conversation[]>("/api/conversations");
  archivedConversations = () => this.request<Conversation[]>("/api/conversations?archived=true");
  searchConversations = (q: string) =>
    this.request<Conversation[]>(`/api/conversations/search?q=${encodeURIComponent(q)}`);
  markConversation = (id: string, mark: { pinned?: boolean; archived?: boolean }) =>
    this.request<Conversation>(`/api/conversations/${id}`, { method: "PATCH", body: JSON.stringify(mark) });
  conversation = (id: string) => this.request<ConversationDetail>(`/api/conversations/${id}`);
  /** Remove a user message (counted from 0 among the chat's user messages) and everything after it. */
  rewindChat = (id: string, userIndex: number) =>
    this.request<{ message: string }>(`/api/conversations/${id}/rewind`, { method: "POST", body: JSON.stringify({ user_index: userIndex }) });
  /** A new chat with this one up to (and including the replies to) a user message. */
  forkChat = (id: string, userIndex: number) =>
    this.request<ConversationDetail>(`/api/conversations/${id}/fork`, { method: "POST", body: JSON.stringify({ user_index: userIndex }) });
  conversationDetails = (id: string) => this.request<ChatDetails>(`/api/conversations/${id}/details`);
  createConversation = (title: string, model: string) =>
    this.request<Conversation>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title, model }),
    });
  renameConversation = (id: string, title: string) =>
    this.request<Conversation>(`/api/conversations/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    });
  moveConversation = (id: string, folderId: string | null) =>
    this.request<Conversation>(`/api/conversations/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ folder_id: folderId ?? "" }),
    });

  folders = () => this.request<Folder[]>("/api/folders");
  createFolder = (name: string) =>
    this.request<Folder>("/api/folders", { method: "POST", body: JSON.stringify({ name }) });
  updateFolder = (id: string, patch: Partial<Pick<Folder, "name" | "collapsed" | "position" | "instructions">>) =>
    this.request<Folder>(`/api/folders/${id}`, { method: "PATCH", body: JSON.stringify(patch) });
  deleteFolder = (id: string) => this.request<void>(`/api/folders/${id}`, { method: "DELETE" });
  folderFiles = (id: string) => this.request<FolderFile[]>(`/api/folders/${id}/files`);
  addFolderFile(id: string, file: File) {
    const form = new FormData();
    form.append("file", file, file.name);
    return this.request<FolderFile>(`/api/folders/${id}/files`, { method: "POST", body: form });
  }
  deleteFolderFile = (id: string, fileId: string) =>
    this.request<void>(`/api/folders/${id}/files/${fileId}`, { method: "DELETE" });
  async folderFileUrl(id: string, fileId: string): Promise<string> {
    const blob = await (await this.raw(`/api/folders/${id}/files/${fileId}`)).blob();
    return URL.createObjectURL(blob);
  }
  folderMemory = (id: string) => this.request<{ brain: boolean; facts: Fact[] }>(`/api/folders/${id}/memory`);

  connectors = () => this.request<Connector[]>("/api/connectors");
  putConnector = (id: string, body: { name?: string; url?: string; api_key?: string; enabled?: boolean }) =>
    this.request<Connector>(`/api/connectors/${id}`, { method: "PUT", body: JSON.stringify(body) });
  testConnector = (id: string) => this.request<Connector>(`/api/connectors/${id}/test`, { method: "POST" });
  deleteConnector = (id: string) => this.request<void>(`/api/connectors/${id}`, { method: "DELETE" });

  personas = () => this.request<Persona[]>("/api/personas");
  addPersona = (p: PersonaFields) => this.request<Persona>("/api/personas", { method: "POST", body: JSON.stringify(p) });
  updatePersona = (id: string, p: Partial<PersonaFields>) =>
    this.request<Persona>(`/api/personas/${id}`, { method: "PATCH", body: JSON.stringify(p) });
  deletePersona = (id: string) => this.request<void>(`/api/personas/${id}`, { method: "DELETE" });
  hooks = () => this.request<{ hooks: Hook[]; events: Record<string, string> }>("/api/hooks");
  addHook = (h: HookFields) => this.request<Hook>("/api/hooks", { method: "POST", body: JSON.stringify(h) });
  updateHook = (id: string, h: Partial<HookFields> & { enabled?: boolean; new_secret?: boolean }) =>
    this.request<Hook>(`/api/hooks/${id}`, { method: "PATCH", body: JSON.stringify(h) });
  deleteHook = (id: string) => this.request<void>(`/api/hooks/${id}`, { method: "DELETE" });
  testHook = (id: string) =>
    this.request<{ ok: boolean; status: number | null; error: string | null }>(`/api/hooks/${id}/test`, { method: "POST" });
  rules = (scope: string) => this.request<RuleListing>(`/api/rules?scope=${encodeURIComponent(scope)}`);
  addRule = (rule: Pick<Rule, "name" | "text" | "scope" | "applies">) =>
    this.request<Rule>("/api/rules", { method: "POST", body: JSON.stringify(rule) });
  updateRule = (id: string, patch: Partial<Pick<Rule, "name" | "text" | "applies" | "enabled">>) =>
    this.request<Rule>(`/api/rules/${id}`, { method: "PATCH", body: JSON.stringify(patch) });
  deleteRule = (id: string) => this.request<void>(`/api/rules/${id}`, { method: "DELETE" });
  setRuleExcluded = (id: string, scope: string, excluded: boolean) =>
    this.request<{ excluded: boolean }>(`/api/rules/${id}/excluded`, {
      method: "PUT",
      body: JSON.stringify({ scope, excluded }),
    });

  memory = (q?: string) => this.request<MemoryState>(`/api/memory${q ? `?q=${encodeURIComponent(q)}` : ""}`);
  addFact = (text: string, category: string) =>
    this.request<Fact>("/api/memory", { method: "POST", body: JSON.stringify({ text, category }) });
  updateFact = (id: string, patch: { text?: string; category?: string }) =>
    this.request<Fact>(`/api/memory/${id}`, { method: "PATCH", body: JSON.stringify(patch) });
  deleteFact = (id: string) => this.request<void>(`/api/memory/${id}`, { method: "DELETE" });
  forgetEverything = () => this.request<{ deleted: number }>("/api/memory?confirm=true", { method: "DELETE" });
  memorySettings = (patch: { enabled?: boolean; auto?: boolean }) =>
    this.request<{ enabled: boolean; auto: boolean }>("/api/memory/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    });

  deleteConversation = (id: string) =>
    this.request<void>(`/api/conversations/${id}`, { method: "DELETE" });
  addMessage = (id: string, message: ChatMessage & { model?: string }) =>
    this.request<unknown>(`/api/conversations/${id}/messages`, {
      method: "POST",
      body: JSON.stringify(message),
    });

  /** Stream a tool-using chat (web access and/or agent mode) as server-sent events. */
  async agentChat(req: AgentRequest, onEvent: (e: AgentEvent) => void, signal?: AbortSignal) {
    const resp = await this.raw("/api/agent/chat", {
      method: "POST",
      body: JSON.stringify(req),
      signal,
    });
    if (!resp.body) throw new Error("No response body");
    const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        const line = part.split("\n").find((l) => l.startsWith("data: "));
        if (line) onEvent(JSON.parse(line.slice(6)) as AgentEvent);
      }
    }
  }
  approve = (
    runId: string,
    callId: string,
    approve: boolean,
    always = false,
    rule?: { index: number; scope: "workspace" | "global" },
  ) =>
    this.request<{ ok: boolean }>(`/api/agent/runs/${runId}/approve`, {
      method: "POST",
      body: JSON.stringify({ call_id: callId, approve, always, rule: rule?.index ?? null, scope: rule?.scope ?? "workspace" }),
    });
  approvalRules = () => this.request<ApprovalRule[]>("/api/approval-rules");
  deleteApprovalRule = (id: string) => this.request<void>(`/api/approval-rules/${id}`, { method: "DELETE" });
  apiKeys = () => this.request<ApiKeyList>("/api/keys");
  createApiKey = (name: string, scope: ApiKeyScope) =>
    this.request<{ key: string; record: ApiKeyInfo }>("/api/keys", {
      method: "POST",
      body: JSON.stringify({ name, scope }),
    });
  revokeApiKey = (id: string) => this.request<void>(`/api/keys/${id}`, { method: "DELETE" });
  providers = () => this.request<ProviderInfo[]>("/api/providers");
  addProvider = (body: { name: string; base_url: string; api_key?: string; skip_test?: boolean }) =>
    this.request<{ providers: ProviderInfo[]; test: ProviderTest | null }>("/api/providers", {
      method: "POST",
      body: JSON.stringify(body),
    });
  updateProvider = (name: string, body: { base_url?: string; api_key?: string; clear_key?: boolean; enabled?: boolean }) =>
    this.request<ProviderInfo[]>(`/api/providers/${encodeURIComponent(name)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    });
  removeProvider = (name: string) =>
    this.request<void>(`/api/providers/${encodeURIComponent(name)}`, { method: "DELETE" });
  testProvider = (name: string) =>
    this.request<ProviderTest>(`/api/providers/${encodeURIComponent(name)}/test`, { method: "POST" });
  workspaces = () => this.request<WorkspaceInfo[]>("/api/workspaces");
  createWorkspace = (name: string, git_url?: string) =>
    this.request<{ name: string }>("/api/workspaces", {
      method: "POST",
      body: JSON.stringify({ name, git_url: git_url || undefined }),
    });
  deleteWorkspace = (name: string) =>
    this.request<void>(`/api/workspaces/${encodeURIComponent(name)}`, { method: "DELETE" });

  generateImage = (req: ImageRequest) =>
    this.request<{ data: { id: string; b64_json: string }[]; seed: number }>(
      "/v1/images/generations",
      { method: "POST", body: JSON.stringify(req) },
    );
  images = () => this.request<GalleryImage[]>("/api/images");
  imageEditors = () => this.request<ImageEditor[]>("/api/images/editors");
  deleteImage = (id: string) => this.request<void>(`/api/images/${id}`, { method: "DELETE" });
  async imageUrl(id: string): Promise<string> {
    const blob = await (await this.raw(`/api/images/${id}`)).blob();
    return URL.createObjectURL(blob);
  }

  async transcribe(model: string, audio: Blob, filename: string): Promise<string> {
    const form = new FormData();
    form.append("model", model);
    form.append("file", audio, filename);
    const body = await this.request<{ text: string }>("/v1/audio/transcriptions", {
      method: "POST",
      body: form,
    });
    return body.text;
  }
  async speak(model: string, input: string, voice?: string, speed = 1): Promise<Blob> {
    const resp = await this.raw("/v1/audio/speech", {
      method: "POST",
      body: JSON.stringify({ model, input, voice, speed, response_format: "wav" }),
    });
    return resp.blob();
  }
  voices = (model: string) =>
    this.request<ModelVoices>(`/api/audio/voices?model=${encodeURIComponent(model)}`);

  customVoices = () => this.request<CustomVoice[]>("/api/voices");
  /** A recorded sample (WAV) or a described voice. */
  addVoice(fields: { name: string; kind: "clone" | "design"; description?: string; transcript?: string; sample?: Blob }) {
    const form = new FormData();
    form.append("name", fields.name);
    form.append("kind", fields.kind);
    if (fields.description) form.append("description", fields.description);
    if (fields.transcript) form.append("transcript", fields.transcript);
    if (fields.sample) form.append("file", fields.sample, "sample.wav");
    return this.request<CustomVoice>("/api/voices", { method: "POST", body: form });
  }
  voiceFromSpeech = (name: string, model: string, voice: string) =>
    this.request<CustomVoice>("/api/voices/from-speech", {
      method: "POST",
      body: JSON.stringify({ name, model, voice }),
    });
  updateVoice = (id: string, fields: { name?: string; description?: string; transcript?: string }) =>
    this.request<CustomVoice>(`/api/voices/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(fields),
    });
  deleteVoice = (id: string) =>
    this.request<void>(`/api/voices/${encodeURIComponent(id)}`, { method: "DELETE" });
  voiceLibrary = () =>
    this.request<{ voices: LibraryVoice[]; models: VoiceRunner[]; suggested: SuggestedRunner[] }>("/api/voices/library");
  /** Where each of your voices can be used, and models to install for those that can't. */
  voiceRunners = () =>
    this.request<{
      models: VoiceRunner[];
      voices: Record<string, { model: string; voice: string }[]>;
      suggested: Partial<Record<"clone" | "design", SuggestedRunner[]>>;
    }>("/api/voices/runners");
  installLibraryVoice = (id: string) =>
    this.request<CustomVoice>("/api/voices/library", { method: "POST", body: JSON.stringify({ id }) });
  async voiceSampleUrl(id: string): Promise<string> {
    return URL.createObjectURL(await (await this.raw(`/api/voices/${encodeURIComponent(id)}/sample`)).blob());
  }

  catalog = () => this.request<Catalog>("/api/catalog");
  installed = () => this.request<InstalledModel[]>("/api/models/installed");
  pulls = () => this.request<PullState[]>("/api/models/pulls");
  pull = (model: string, engine?: string) =>
    this.request<PullState>("/api/models/pull", {
      method: "POST",
      body: JSON.stringify({ model, engine }),
    });
  /** The whole model table (filtered and sorted in the browser). */
  catalogModels = () => this.request<ModelTable>("/api/catalog/models");
  /** Search Hugging Face beyond the standard listing. */
  searchModels = (q: string) =>
    this.request<{ models: ModelRow[] }>(`/api/catalog/search?q=${encodeURIComponent(q)}`);

  settings = () => this.request<AppSettings>("/api/settings");
  saveHfToken = (token: string) =>
    this.request<HfStatus>("/api/settings/huggingface", {
      method: "PUT",
      body: JSON.stringify({ token }),
    });
  clearHfToken = () => this.request<HfStatus>("/api/settings/huggingface", { method: "DELETE" });

  async uploadImage(file: File): Promise<string> {
    const form = new FormData();
    form.append("file", file, file.name);
    return (await this.request<{ id: string }>("/api/images/upload", { method: "POST", body: form })).id;
  }
  saveModelDefault = (capability: string, model: string | null) =>
    this.request<AppSettings["models"]>("/api/settings/models", {
      method: "PUT",
      body: JSON.stringify({ capability, model }),
    });
  saveVoice = (voice: string | null) =>
    this.request<{ voice: string | null }>("/api/settings/voice", {
      method: "PUT",
      body: JSON.stringify({ voice }),
    });
  saveContextLength = (tokens: number | null) =>
    this.request<ContextInfo>("/api/settings/context", {
      method: "PUT",
      body: JSON.stringify({ tokens }),
    });
  saveGithubToken = (token: string) =>
    this.request<GitHubStatus>("/api/settings/github", { method: "PUT", body: JSON.stringify({ token }) });
  clearGithubToken = () => this.request<GitHubStatus>("/api/settings/github", { method: "DELETE" });
  setGithubEnabled = (enabled: boolean) =>
    this.request<GitHubStatus>("/api/settings/github/enabled", { method: "PUT", body: JSON.stringify({ enabled }) });
  saveWebAccess = (enabled: boolean) =>
    this.request<{ web_access: boolean }>("/api/settings/web", {
      method: "PUT",
      body: JSON.stringify({ enabled }),
    });

  saveSearxng = (searxng_url: string | null) =>
    this.request<SearchInfo>("/api/settings/search", {
      method: "PUT",
      body: JSON.stringify({ searxng_url }),
    });

  testSearch = (query: string) =>
    this.request<SearchTest>("/api/settings/search/test", {
      method: "POST",
      body: JSON.stringify({ query }),
    });

  audioList = () => this.request<GalleryAudio[]>("/api/audio");
  deleteAudio = (id: string) => this.request<void>(`/api/audio/${id}`, { method: "DELETE" });
  async audioUrl(id: string): Promise<string> {
    return URL.createObjectURL(await (await this.raw(`/api/audio/${id}`)).blob());
  }

  generateVideo = (req: VideoRequest) =>
    this.request<{ id: string }>("/v1/videos/generations", { method: "POST", body: JSON.stringify(req) });
  videoJobs = () => this.request<VideoJob[]>("/api/videos/jobs");
  videos = () => this.request<GalleryVideo[]>("/api/videos");
  deleteVideo = (id: string) => this.request<void>(`/api/videos/${id}`, { method: "DELETE" });
  async videoUrl(id: string): Promise<string> {
    return URL.createObjectURL(await (await this.raw(`/api/videos/${id}`)).blob());
  }
  deleteModel = (model: string) =>
    this.request<void>(`/api/models/${model.split("/").map(encodeURIComponent).join("/")}`, {
      method: "DELETE",
    });

  /** Stream a chat completion. Calls onDelta with content and/or reasoning ("thinking") text. */
  async streamChat(
    model: string,
    messages: ChatMessage[],
    onDelta: (d: { content?: string; reasoning?: string }) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: `Bearer ${this.key}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        messages: messages.map(({ role, content }) => ({ role, content })),
        stream: true,
      }),
      signal,
    });
    if (resp.status === 401) throw new AuthError("Invalid API key");
    if (!resp.ok || !resp.body) throw new Error(`Chat failed (${resp.status}): ${await resp.text()}`);

    const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (!data || data === "[DONE]") continue;
        const delta = JSON.parse(data).choices?.[0]?.delta ?? {};
        const reasoning = delta.reasoning ?? delta.reasoning_content;
        if (delta.content || reasoning) onDelta({ content: delta.content, reasoning });
      }
    }
  }
}

export type ChatMessage = {
  role: "system" | "user" | "assistant";
  content: string;
  reasoning?: string;
};

export type Fit = "gpu" | "light" | "partial" | "cpu" | "too_large" | "unknown";

export type SortKey = "perfect" | "fit" | "size_asc" | "size_desc" | "name" | "popular";

/** One installable model: a variant plus its family's details. */
export type ModelRow = Variant & {
  family_id: string;
  name: string;
  publisher: string;
  license: string | null;
  description: string;
  engine: string;
  source?: "curated" | "ollama" | "huggingface";
  url?: string;
  tools?: boolean;
  popularity?: number;
  downloads?: number;
  downloads_scope?: "model" | "family";
  /** When the model was last updated (epoch seconds), if the source says. */
  updated?: number | null;
  unsupported?: string | null;
  engine_note: string | null;
  engine_installed: boolean;
  /** What the model won't do: content it refuses, license restrictions, weak spots. */
  limits?: ModelLimit[];
};

export type ModelLimit = { kind: "content" | "open" | "license" | "quality"; text: string };

export type ModelTable = { models: ModelRow[]; hardware: Hardware; hf_token_set: boolean };

export type HfStatus = { token_set: boolean; username: string | null; source: "env" | "ui" | null };

export type ModelChoice = {
  pinned: string | null;
  best: string | null;
  installed: { id: string; name: string; fit: Fit }[];
};

export type SearchInfo = {
  providers: string[];
  bundled_searxng: boolean;
  /** SearXNG chosen in Settings; null = the environment's or the built-in one. */
  searxng_url: string | null;
  env_searxng_url: string | null;
};

export type SearchTest = {
  ok: boolean;
  provider?: string;
  skipped?: string[];
  error?: string;
  results: { title: string; url: string }[];
};

export type AppSettings = {
  version: string;
  huggingface: HfStatus;
  search: SearchInfo;
  web_access: boolean;
  /** Default text-to-speech voice; null = the model's own default. */
  voice: string | null;
  models: Record<"chat" | "coding" | "image" | "video" | "speech" | "transcription", ModelChoice>;
  context: ContextInfo;
  github: GitHubStatus;
};

/** GitHub, built in as a connected app; its token is also agent mode's for git. */
export type GitHubStatus = {
  token_set: boolean;
  username: string | null;
  scopes: string[];
  source: "env" | "ui" | null;
  enabled: boolean;
  tools: { name: string; description: string; changes: boolean }[];
};

/** The context window chats use (tokens): chosen in Settings, else the server's default. */
export type ContextInfo = {
  tokens: number;
  chosen: number | null;
  default: number;
  choices: number[];
  bundled_ollama: boolean;
  ollama: boolean;
  /** The longest context each installed model was trained for. */
  model_limits: Record<string, number>;
};

export type GalleryAudio = {
  id: string;
  model: string;
  text: string;
  created_at: number;
  params: { voice: string; speed: number; voice_name?: string };
};

export type Attachment =
  | { type: "image"; id: string }
  | { type: "video"; job_id: string }
  | { type: "audio"; id: string };

export type VideoRequest = {
  model: string;
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  frames?: number;
  fps?: number;
  steps?: number;
  seed?: number;
};

export type VideoJob = {
  id: string;
  model: string;
  prompt: string;
  status: "queued" | "running" | "done" | "error";
  phase: string;
  step: number;
  steps: number;
  error: string | null;
  started_at: number;
  finished_at?: number;
  params: { width: number; height: number; frames: number; fps: number };
};

export type GalleryVideo = {
  id: string;
  model: string;
  prompt: string;
  created_at: number;
  params: {
    width: number;
    height: number;
    frames: number;
    fps: number;
    seed: number;
    steps: number | null;
    seconds: number | null;
    negative_prompt: string | null;
  };
};

export type Capability = "chat" | "image" | "video" | "transcription" | "speech";

export type ModelInfo = {
  id: string;
  capability: Capability;
  tools?: boolean | null;
  name?: string;
  default_size?: number;
  negative_prompt?: boolean;
  default_width?: number;
  default_height?: number;
  default_frames?: number;
  fps?: number;
};

export type RuleApplies = "always" | "chat" | "agent";

/** An app (MCP server) whose tools chat can use. "changes": the tool asks before it runs. */
export type Connector = {
  id: string;
  name: string;
  url: string;
  enabled: boolean;
  source: "user" | "hub";
  has_key: boolean;
  server?: string;
  error?: string | null;
  tools?: { name: string; description: string; changes: boolean }[];
};

export type Rule = {
  id: string;
  name: string;
  text: string;
  scope: string;
  applies: RuleApplies;
  enabled: boolean;
};

export type RuleListing = {
  scope: string;
  rules: Rule[];
  inherited: (Rule & { excluded: boolean })[];
  project: { name: string; text: string }[];
};

export type ChatSettings = { mode?: "chat" | "agent"; web?: boolean; workspace?: string | null; persona?: string | null };

export type Folder = {
  id: string;
  name: string;
  position: number;
  collapsed: boolean;
  created_at: number;
  instructions?: string;
};

export type FolderFile = {
  id: string;
  folder_id: string;
  name: string;
  mime: string;
  size: number;
  chars: number;
  pages: number;
  image_id: string | null;
  created_at: number;
};

export type Fact = {
  id: string;
  text: string;
  category: string;
  source_conversation_id: string | null;
  created_at: number;
  updated_at: number;
  last_used_at: number | null;
};

export type MemoryState = {
  facts: Fact[];
  enabled: boolean;
  auto: boolean;
  embedding_model: string | null;
  categories: string[];
  brain?: { total: number; kinds: Record<string, number>; moved: { moved: number; moved_at: number } | null };
};

export type Conversation = {
  id: string;
  title: string;
  model: string | null;
  folder_id?: string | null;
  settings: ChatSettings;
  created_at: number;
  updated_at: number;
  pinned?: boolean;
  archived_at?: number | null;
  match?: string | null;
};

export type StoredMessage = {
  id: string;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  reasoning: string | null;
  meta: {
    tool_calls?: { id: string; function: { name: string; arguments: string } }[];
    tool_call_id?: string;
    name?: string;
    ok?: boolean;
    attachments?: Attachment[];
    stats?: ReplyStats;
  } | null;
};

/** Quick details of one reply (token counts are estimates when `estimated`). */
export type ReplyStats = {
  model: string;
  ttft_ms: number | null;
  duration_ms: number | null;
  thinking_ms: number | null;
  output_tokens: number;
  input_tokens: number;
  tokens_per_sec: number | null;
  estimated: boolean;
  tool_calls?: number;
};

export type ConversationDetail = Conversation & { messages: StoredMessage[] };

export type AgentRequest = {
  model: string;
  message: string;
  conversation_id?: string | null;
  mode: "chat" | "agent";
  workspace?: string | null;
  auto_approve: boolean;
  folder_id?: string | null;
  persona_id?: string | null;
};

export type Persona = {
  id: string;
  name: string;
  emoji: string;
  instructions: string;
  model: string | null;
  voice: string | null;
  memory: boolean;
  apps: boolean;
  web: boolean;
  shared: boolean;
  mine: boolean;
};

export type PersonaFields = Omit<Persona, "id" | "mine">;

export type AgentEvent =
  | { type: "start"; run_id: string; conversation_id: string }
  | { type: "model"; model: string; purpose: "chat" | "coding" }
  | { type: "text" | "reasoning"; delta: string }
  | {
      type: "tool_call";
      id: string;
      name: string;
      arguments: Record<string, unknown> | string;
      summary: string;
      needs_approval: boolean;
      offers?: ApprovalOffer[];
      risks?: string[];
      workspace?: string | null;
      allowed_by?: string | null;
    }
  | { type: "tool_result"; id: string; ok: boolean; output: string; attachments?: Attachment[] }
  | { type: "notice"; message: string }
  | { type: "answer_done" }
  | ({ type: "stats" } & ReplyStats)
  | { type: "memory"; action: MemoryAction; text: string; id?: string }
  | ({ type: "subagent" } & SubAgent)
  | { type: "error"; message: string }
  | { type: "done" };

/** A rule the approval card offers ("Always allow `git clone`"). */
export type ApprovalOffer = { label: string; kind: "command" | "file" | "tool"; workspace_only: boolean };

export type ApprovalRule = {
  id: string;
  kind: "command" | "file" | "tool";
  label: string;
  scope: string;
  created_at: number;
};

export type ApiKeyScope = "full" | "openai";
export type ApiKeyInfo = {
  id: string;
  name: string;
  scope: ApiKeyScope | "hub" | "read" | "read-chats";
  scopes?: string[];
  source?: "hub";
  hint: string;
  created_at: number;
  last_used_at: number | null;
};
export type ApiKeyList = { main: { source: "env" | "file" }; keys: ApiKeyInfo[]; you: string | null };

export type ProviderInfo = {
  name: string;
  kind: string;
  base_url: string;
  key_set: boolean;
  enabled: boolean;
  source: "ollama" | "env" | "settings";
};
export type ProviderTest = { ok: boolean; error?: string; models?: number; sample?: string[] };

export type MemoryAction = "remembered" | "updated" | "removed" | "failed" | "recalled" | "proposed" | "linked" | "answered";

/** What memory did in one chat (``exists``: the fact is still remembered). */
export type MemoryLogEntry = {
  id: string;
  action: MemoryAction;
  text: string;
  memory_id: string | null;
  created_at: number;
  exists: boolean;
};

/** Another model the chat handed work to: one asked for its view, or a media model. */
export type SubAgent = {
  id: string;
  kind: "ask" | "image" | "video" | "speech";
  model: string;
  task: string;
  status: "running" | "done" | "failed" | "stopped";
  result: string | null;
  started_at: number;
  finished_at: number | null;
};

export type ChatDetails = { memories: MemoryLogEntry[]; subagents: SubAgent[] };

export type WorkspaceInfo = {
  name: string;
  modified: number;
  git: { branch: string | null; remote: string | null; changes: number } | null;
};

export type ImageRequest = {
  model: string;
  prompt: string;
  size?: string;
  n?: number;
  negative_prompt?: string;
  steps?: number;
  seed?: number;
  image_id?: string;
  strength?: number;
  mask?: string;
  mask_box?: [number, number, number, number];
};

export type ImageEditor = { id: string; name: string; inpaint: boolean };

export type GalleryImage = {
  id: string;
  model: string;
  prompt: string;
  created_at: number;
  params: {
    width: number;
    height: number;
    steps: number;
    guidance: number;
    seed: number;
    negative_prompt: string | null;
    seconds: number | null;
    edited_from?: string | null;
    masked?: string | null;
  };
};

export type Variant = {
  tag: string;
  params: string;
  size_gb: number | null;
  size_estimated?: boolean;
  requires_token?: boolean;
  gated?: boolean;
  best?: boolean;
  needed_gb: number | null;
  use_cases: string[];
  fit: Fit;
  installed: boolean;
  disk_ok: boolean;
};

export type Family = {
  id: string;
  name: string;
  publisher: string;
  license: string;
  description: string;
  engine: string;
  engine_available: boolean;
  engine_installed: boolean;
  tools?: boolean;
  source?: "curated" | "ollama" | "huggingface";
  url?: string;
  popularity?: number;
  unsupported?: string | null;
  engine_note: string | null;
  use_cases: string[];
  variants: Variant[];
};

export type Hardware = {
  gpus: { name: string; vram_total_gb: number; vram_free_gb: number }[];
  vram_total_gb: number;
  ram_total_gb: number | null;
  ram_available_gb: number | null;
  cpu_count: number | null;
  disk_free_gb: number | null;
  vram_override: boolean;
};

export type Catalog = {
  hardware: Hardware;
  use_cases: { id: string; name: string; description: string }[];
  engines: { id: string; name: string; available: boolean; note?: string }[];
  families: Family[];
  recommendations: Record<string, string[]>;
  ollama_online: boolean;
  hf_token_set: boolean;
};

export type InstalledModel = {
  name: string;
  size_gb: number;
  family: string | null;
  parameters: string | null;
  quantization: string | null;
};

export type PullState = {
  model: string;
  status: string;
  completed: number;
  total: number;
  done: boolean;
  error: string | null;
};

/** One of the user's own voices: a recorded sample ("clone") or a described voice ("design"). */
export type CustomVoice = {
  id: string;
  name: string;
  kind: "clone" | "design";
  description: string | null;
  transcript: string | null;
  seconds: number | null;
  created_at: number;
  transcribed?: boolean;
  /** Installed from the voice library: where from, and the credit its license asks for. */
  source?: string | null;
  credit?: string | null;
  /** What the voice library knows about it (installed from the library only). */
  meta?: VoiceLabels;
};

/** A ready-made voice sample from the voice library. */
/** What's known about a voice; anything missing shows as "Uncategorized". */
export type VoiceLabels = {
  gender?: string;
  estimated?: boolean;
  age?: number;
  accent?: string;
  region?: string;
  language?: string;
  style?: string;
};

export type LibraryVoice = VoiceLabels & {
  id: string;
  name: string;
  collection: string;
  license: string;
  credit: string;
  preview: string;
  installed: string | null;
  runs_on: string[];
};

/** An installed speech model that can speak library voices: built in (Kyutai 1.6B, some of
 * them) or by copying the sample (some only once it has a transcript). */
export type VoiceRunner = {
  id: string;
  name: string;
  how: "built_in" | "copies" | "copies_with_text" | "describes";
  kinds: ("clone" | "design")[];
  needs_text: boolean;
  built_in: boolean;
};

/** A speech model to install so library voices have something to run on. */
export type SuggestedRunner = { tag: string; name: string; fit: Fit | null; size_gb: number | null; note: string };

/** A built-in voice's name and labels; ``group`` is the set it belongs to, if the model has sets. */
export type VoiceDetail = VoiceLabels & { name: string; group?: string };

/** A speech model's voices: built-in ones, and the user's voices it can speak in. */
export type ModelVoices = {
  voices: string[];
  /** Names, languages and genders for voices whose ids don't say (absent for Kokoro). */
  details?: Record<string, VoiceDetail>;
  accepts: ("clone" | "design")[];
  needs_text: boolean;
  custom: CustomVoice[];
};

export type HookFields = { name: string; url: string; kind: "events" | "context"; events: string[]; everyone: boolean };
export type Hook = HookFields & {
  id: string;
  secret: string;
  enabled: boolean;
  last_at: number | null;
  last_status: number | null;
  last_error: string | null;
};
