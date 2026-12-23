import { appTool, statusOf } from "./chatStatus";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { MarkdownPre } from "../markdownCode";
import remarkGfm from "remark-gfm";
import {
  Api,
  getPref,
  setPref,
  type AgentEvent,
  type ApprovalOffer,
  type Attachment,
  type ChatDetails as Details,
  type ModelInfo,
  type ReplyStats,
  type StoredMessage,
  type WorkspaceInfo,
  type Persona,
} from "../api";
import { AttachmentView, ImageView } from "../media";
import { SpeechQueue, speakable, type SpeechState } from "../speech";
import { canRecord, extensionFor, useRecorder } from "../recorder";
import { Icon } from "@amy-workspaice/suite/icons";
import { ChatDetails, type Focus, type Section, type Turn } from "./ChatDetails";

const AUTO = "auto";

type Props = {
  api: Api;
  conversationId: string | null;
  folderId?: string | null;
  folderName?: string;
  onOpenMemory?: () => void;
  models: ModelInfo[] | null;
  sttModel?: string;
  ttsModel?: string;
  onSaved: (id: string) => void;
  /** Switch to another chat (e.g. one made with "New chat from here"). */
  onOpenChat?: (id: string) => void;
  onBrowseModels?: () => void;
  canUseAgent?: boolean;
  onOpenRules?: (scope: string) => void;
};

type ToolStatus = "awaiting" | "running" | "ok" | "error";

type Item =
  | { kind: "user"; content: string }
  | { kind: "assistant"; content: string; reasoning: string; stats?: ReplyStats }
  | { kind: "notice"; text: string; memory?: boolean }
  | {
      kind: "tool";
      id: string;
      name: string;
      summary: string;
      args: Record<string, unknown> | string;
      status: ToolStatus;
      output?: string;
      attachments?: Attachment[];
      offers?: ApprovalOffer[];
      risks?: string[];
      workspace?: string | null;
      allowedBy?: string | null;
    };

type Mode = "chat" | "agent";

const SUMMARY_ARG: Record<string, string> = {
  web_search: "query",
  fetch_url: "url",
  list_files: "path",
  read_file: "path",
  search_files: "pattern",
  write_file: "path",
  edit_file: "path",
  run_command: "command",
  generate_image: "prompt",
  edit_image: "instruction",
  generate_video: "prompt",
  speak: "text",
  ask_models: "question",
  recall_memory: "query",
};

/** Tools whose result is media shown in the chat. */
const MEDIA_TOOLS = new Set(["generate_image", "edit_image", "generate_video", "speak"]);
const FILE_TOOLS = new Set(["write_file", "edit_file"]);

const TOOL_LABEL: Record<string, string> = {
  web_search: "Searched the web",
  fetch_url: "Read page",
  list_files: "Listed files",
  read_file: "Read file",
  search_files: "Searched files",
  write_file: "Write file",
  edit_file: "Edit file",
  run_command: "Run command",
  generate_image: "Image",
  edit_image: "Edit",
  generate_video: "Video",
  speak: "Voice",
  ask_models: "Asked other models",
  recall_memory: "Looked in memory",
};

/** A tool's label: ours from the list above; an app's ("docs_append_text") as "Docs: append text". */
function toolLabel(name: string): string {
  return TOOL_LABEL[name] ?? appTool(name);
}

const ATTACHED = /\[Attached image: image_id=([a-f0-9]+)(?: \(([^)]*)\))?\]/g;

function attachedIds(text: string): string[] {
  return [...text.matchAll(ATTACHED)].map((m) => m[1]);
}

function parseArgs(raw: string): Record<string, unknown> | string {
  try {
    const v = JSON.parse(raw || "{}");
    return v && typeof v === "object" ? v : raw;
  } catch {
    return raw;
  }
}

function summaryOf(name: string, args: Record<string, unknown> | string): string {
  const key = SUMMARY_ARG[name];
  return typeof args === "object" && key && args[key] != null ? String(args[key]) : "";
}

/** The chat's items in the shape the status line reads. */
function forStatus(items: Item[]) {
  return items.map((i) => (i.kind === "assistant" ? { kind: i.kind, hasAnswer: !!splitThinking(i.content).answer } : i));
}

/** Rebuild display items (including tool cards) from saved messages. */
function itemsFrom(messages: StoredMessage[]): Item[] {
  const items: Item[] = [];
  for (const m of messages) {
    if (m.role === "user") items.push({ kind: "user", content: m.content });
    else if (m.role === "assistant") {
      if (m.content || m.reasoning) {
        items.push({ kind: "assistant", content: m.content, reasoning: m.reasoning ?? "", stats: m.meta?.stats });
      }
      for (const call of m.meta?.tool_calls ?? []) {
        const args = parseArgs(call.function.arguments);
        items.push({
          kind: "tool",
          id: call.id,
          name: call.function.name,
          args,
          summary: summaryOf(call.function.name, args),
          status: "error",
          output: "(no result recorded)",
        });
      }
    } else if (m.role === "tool") {
      const tool = items.find((i) => i.kind === "tool" && i.id === m.meta?.tool_call_id);
      if (tool && tool.kind === "tool") {
        tool.status = m.meta?.ok ? "ok" : "error";
        tool.output = m.content;
        tool.attachments = m.meta?.attachments;
      }
    }
  }
  return items;
}

/** Whether nothing the model did (a reply or tool use) follows item i in its turn. */
function endsTurn(items: Item[], i: number): boolean {
  for (const next of items.slice(i + 1)) {
    if (next.kind === "user") return true;
    if (next.kind === "assistant" || next.kind === "tool") return false;
  }
  return true;
}

/** Each user message with the thinking and tool use behind its answer (the Details panel). */
function turnsFrom(items: Item[]): Turn[] {
  const turns: Turn[] = [];
  for (const item of items) {
    if (item.kind === "user") {
      turns.push({ prompt: item.content.replace(ATTACHED, "").trim().slice(0, 140), steps: [] });
      continue;
    }
    const turn = turns[turns.length - 1];
    if (!turn) continue;
    if (item.kind === "assistant") {
      const text = thinkingOf(item.content, item.reasoning);
      if (text) turn.steps.push({ kind: "thought", text });
    } else if (item.kind === "tool") {
      const ok = item.status === "ok" ? true : item.status === "error" ? false : null;
      turn.steps.push({ kind: "tool", label: toolLabel(item.name), summary: item.summary, ok });
    }
  }
  return turns;
}

export function ChatView({
  api,
  conversationId,
  folderId,
  folderName,
  onOpenMemory,
  models,
  sttModel,
  ttsModel,
  onSaved,
  onOpenChat,
  onBrowseModels,
  onOpenRules,
  canUseAgent = true,
}: Props) {
  const [model, setModel] = useState("");
  const [persona, setPersona] = useState("");
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [items, setItems] = useState<Item[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(!!conversationId);
  const [error, setError] = useState("");
  const [mode, setMode] = useState<Mode>(canUseAgent ? (getPref("mode") as Mode) || "chat" : "chat");
  const [pendingImages, setPendingImages] = useState<{ id: string; name: string }[]>([]);
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const [workspace, setWorkspace] = useState(getPref("workspace"));
  const [autoApprove, setAutoApprove] = useState(false);
  const [readAloud, setReadAloud] = useState(getPref("readAloud") === "on");
  const [readerState, setReaderState] = useState<SpeechState>("idle");
  const reader = useRef<{ turn: number; q: SpeechQueue; done: boolean } | null>(null);
  const [workspaces, setWorkspaces] = useState<WorkspaceInfo[] | null>(null);
  const convId = useRef(conversationId);
  const created = useRef<string | null>(null);
  const runId = useRef<string | null>(null);
  const sendCount = useRef(0);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const autoPick = useRef("");
  const [detailsOpen, setDetailsOpen] = useState(() => getPref("chatDetails") === "open" && window.innerWidth > 860);
  const [details, setDetails] = useState<Details | null>(null);
  const [focus, setFocus] = useState<Focus | null>(null);
  const ids = models?.map((m) => m.id) ?? [];
  const modelInfo = models?.find((m) => m.id === model);

  function loadDetails() {
    const id = convId.current;
    if (id) api.conversationDetails(id).then(setDetails).catch(() => {});
  }

  function showDetails(section: Section, turn?: number) {
    setDetailsOpen(true);
    setPref("chatDetails", "open");
    setFocus((f) => ({ section, turn, nonce: (f?.nonce ?? 0) + 1 }));
  }

  function hideDetails() {
    setDetailsOpen(false);
    setPref("chatDetails", "closed");
  }

  async function forget(memoryId: string) {
    try {
      await api.deleteFact(memoryId);
      loadDetails();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function upsertSubagent(agent: Details["subagents"][number]) {
    setDetails((d) => {
      const base = d ?? { memories: [], subagents: [] };
      const others = base.subagents.filter((a) => a.id !== agent.id);
      return { ...base, subagents: [...others, agent].sort((a, b) => a.started_at - b.started_at) };
    });
  }

  useEffect(loadDetails, [api, conversationId]);

  useEffect(() => {
    api
      .personas()
      .then(setPersonas)
      .catch(() => setPersonas([]));
  }, [api]);

  const personaInfo = personas.find((p) => p.id === persona);

  useEffect(() => {
    if (!conversationId || conversationId === created.current) return;
    let cancelled = false;
    api
      .conversation(conversationId)
      .then((c) => {
        if (cancelled) return;
        setItems(itemsFrom(c.messages));
        if (c.model) setModel(c.model);
        if (c.settings?.mode && (canUseAgent || c.settings.mode === "chat")) setMode(c.settings.mode);
        if (c.settings?.workspace) setWorkspace(c.settings.workspace);
        setPersona(c.settings?.persona ?? "");
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [api, conversationId]);

  useEffect(() => {
    if (!ids.length || model === AUTO || ids.includes(model)) return;
    const last = getPref("model") || AUTO;
    setModel(last === AUTO || ids.includes(last) ? last : AUTO);
  }, [ids.join(","), model]);

  const refreshWorkspaces = () =>
    api
      .workspaces()
      .then(setWorkspaces)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));

  useEffect(() => {
    if (mode === "agent" && workspaces === null) void refreshWorkspaces();
  }, [mode]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [items]);
  useEffect(() => () => abort.current?.abort(), []);

  const noModels = models !== null && models.length === 0;

  function appendText(field: "content" | "reasoning", delta: string) {
    setItems((prev) => {
      const last = prev[prev.length - 1];
      if (last?.kind === "assistant") {
        return [...prev.slice(0, -1), { ...last, [field]: last[field] + delta }];
      }
      return [...prev, { kind: "assistant", content: "", reasoning: "", [field]: delta }];
    });
  }

  function updateTool(id: string, patch: Partial<Extract<Item, { kind: "tool" }>>) {
    setItems((prev) => prev.map((i) => (i.kind === "tool" && i.id === id ? { ...i, ...patch } : i)));
  }

  function onEvent(e: AgentEvent) {
    switch (e.type) {
      case "model": {
        if (e.model === autoPick.current) break;
        const first = !autoPick.current;
        autoPick.current = e.model;
        const why = e.purpose === "coding" ? "the coding model" : "the chat model";
        if (!first || e.purpose === "coding") {
          setItems((prev) => [...prev, { kind: "notice", text: `Auto: answering with ${e.model.split("/").pop()}, ${why}` }]);
        }
        break;
      }
      case "start":
        runId.current = e.run_id;
        if (!convId.current) {
          convId.current = created.current = e.conversation_id;
          onSaved(e.conversation_id);
        }
        loadDetails();
        break;
      case "text":
        appendText("content", e.delta);
        break;
      case "reasoning":
        appendText("reasoning", e.delta);
        break;
      case "tool_call":
        setItems((prev) => [
          ...prev,
          {
            kind: "tool",
            id: e.id,
            name: e.name,
            args: e.arguments,
            summary: e.summary,
            status: e.needs_approval ? "awaiting" : "running",
            offers: e.offers,
            risks: e.risks,
            workspace: e.workspace,
            allowedBy: e.allowed_by,
          },
        ]);
        break;
      case "tool_result":
        updateTool(e.id, { status: e.ok ? "ok" : "error", output: e.output, attachments: e.attachments });
        break;
      case "notice":
        setItems((prev) => [...prev, { kind: "notice", text: e.message }]);
        break;
      case "stats": {
        const { type: _, ...stats } = e;
        setItems((prev) => {
          const last = prev[prev.length - 1];
          return last?.kind === "assistant" && !last.stats ? [...prev.slice(0, -1), { ...last, stats }] : prev;
        });
        break;
      }
      case "answer_done":
        setBusy(false);
        break;
      case "memory": {
        const verb = { remembered: "Remembered", updated: "Updated memory", removed: "Forgot", failed: "Couldn't update memory", recalled: "Recalled", proposed: "Waiting for you in Brain", linked: "Connected", answered: "Answered Brain's question" }[e.action];
        setItems((prev) => [...prev, { kind: "notice", text: `${verb}: ${e.text}`, memory: true }]);
        loadDetails();
        break;
      }
      case "subagent": {
        const { type: _, ...agent } = e;
        upsertSubagent(agent);
        break;
      }
      case "error":
        setError(e.message);
        break;
    }
  }

  async function decide(id: string, approve: boolean, always = false, rule?: RuleChoice) {
    if (!runId.current) return;
    try {
      await api.approve(runId.current, id, approve, always, rule);
      updateTool(id, { status: approve ? "running" : "error", output: approve ? undefined : "Denied." });
      if (always && approve) setAutoApprove(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function sendWithTools(text: string) {
    await api.agentChat(
      {
        model,
        message: text,
        conversation_id: convId.current,
        mode,
        workspace: mode === "agent" ? workspace || null : null,
        auto_approve: autoApprove,
        folder_id: convId.current ? undefined : folderId,
        persona_id: persona,
      },
      onEvent,
      abort.current?.signal,
    );
    if (convId.current) onSaved(convId.current);
  }

  async function attachFiles(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true);
    setError("");
    try {
      for (const file of Array.from(files)) {
        if (file.type.startsWith("image/")) {
          const id = await api.uploadImage(file);
          setPendingImages((p) => [...p, { id, name: file.name }]);
        } else if (file.type.startsWith("audio/") || file.type.startsWith("video/")) {
          if (!sttModel) throw new Error("Install a speech-to-text model (e.g. Whisper) to attach audio.");
          const text = await api.transcribe(sttModel, file, file.name);
          setInput((v) => `${v ? `${v}\n\n` : ""}Transcript of ${file.name}:\n${text}`);
        } else {
          throw new Error(`${file.name}: only images and audio can be attached.`);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function send() {
    const typed = input.trim();
    if ((!typed && !pendingImages.length) || !model || busy) return;
    const notes = pendingImages.map((p) => `[Attached image: image_id=${p.id} (${p.name.replace(/[()\]]/g, "")})]`);
    const text = [typed || "Here's an image.", ...notes].join("\n\n");
    setPendingImages([]);
    setInput("");
    await sendText(text);
  }

  /** Resend: the latest message again (its reply, if any, is removed first). */
  async function resend(userIndex: number) {
    if (busy || !model) return;
    const users = items.filter((i) => i.kind === "user");
    const target = users[userIndex];
    if (!target || target.kind !== "user") return;
    setError("");
    try {
      if (convId.current) await api.rewindChat(convId.current, userIndex);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    const at = items.indexOf(target);
    setItems((prev) => prev.slice(0, at));
    await sendText(target.content);
  }

  /** New chat from here: a copy of this chat up to the end of that message's turn. */
  async function forkFrom(userIndex: number) {
    if (!convId.current) return;
    try {
      const made = await api.forkChat(convId.current, userIndex);
      onOpenChat?.(made.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function sendText(text: string) {
    setItems((prev) => [...prev, { kind: "user", content: text }]);
    setBusy(true);
    setError("");
    abort.current = new AbortController();
    const mine = ++sendCount.current;
    try {
      await sendWithTools(text);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      loadDetails();
      if (sendCount.current !== mine) return;
      setBusy(false);
      runId.current = null;
      setItems((prev) =>
        prev.map((i) => (i.kind === "tool" && (i.status === "running" || i.status === "awaiting") ? { ...i, status: "error", output: i.output ?? "Stopped." } : i)),
      );
    }
  }

  const toolbar = (
    <div className="chat-toolbar">
      <div className="segmented small" hidden={!canUseAgent}>
        {(["chat", "agent"] as Mode[]).map((m) => (
          <button
            key={m}
            type="button"
            className={mode === m ? "active" : ""}
            disabled={busy}
            onClick={() => {
              setMode(m);
              setPref("mode", m);
            }}
          >
            {m === "chat" ? "Chat" : "Agent"}
          </button>
        ))}
      </div>
      {mode === "agent" && (
        <>
          <WorkspacePicker
            api={api}
            value={workspace}
            workspaces={workspaces}
            disabled={busy}
            onChange={(w) => {
              setWorkspace(w);
              setPref("workspace", w);
            }}
            onCreated={async (name) => {
              await refreshWorkspaces();
              setWorkspace(name);
              setPref("workspace", name);
            }}
          />
          {workspace && onOpenRules && (
            <button type="button" className="link small" title="Rules Amy follows in this workspace" onClick={() => onOpenRules(`workspace:${workspace}`)}>
              Rules
            </button>
          )}
          <label className="auto-approve" title="Run commands and edit files without asking">
            <input type="checkbox" checked={autoApprove} onChange={(e) => setAutoApprove(e.target.checked)} />
            Auto-approve
          </label>
        </>
      )}
      {modelInfo?.tools === false && (
        <span className="warn small">
          This model can't use tools (web search, images, video). Pick one tagged "Tools" for those.
        </span>
      )}
    </div>
  );

  const composer = (
    <div className="composer-wrap">
      {toolbar}
      {pendingImages.length > 0 && (
        <div className="pending-attachments">
          {pendingImages.map((p) => (
            <span key={p.id} className="pending-chip">
              <Icon name="image" /> {p.name}
              <button type="button" aria-label="Remove" onClick={() => setPendingImages((x) => x.filter((y) => y.id !== p.id))}>
                <Icon name="close" size={14} />
              </button>
            </span>
          ))}
        </div>
      )}
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          void send();
        }}
      >
        <textarea
          value={input}
          rows={1}
          disabled={noModels}
          placeholder={
            noModels
              ? "Install a model to start chatting"
              : mode === "agent"
                ? "Describe a change or feature…"
                : "Message Amy…"
          }
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void send();
            }
          }}
        />
        <input
          ref={fileInput}
          type="file"
          hidden
          multiple
          accept="image/*,audio/*"
          onChange={(e) => void attachFiles(e.target.files)}
        />
        <button
          type="button"
          className="icon-button"
          title="Attach an image (to edit or discuss) or an audio file (to transcribe)"
          disabled={uploading || noModels}
          onClick={() => fileInput.current?.click()}
        >
          {uploading ? "…" : <Icon name="attach" size={18} label="Attach image" />}
        </button>
        <MicButton api={api} model={sttModel} onText={(t) => setInput((v) => (v ? `${v} ${t}` : t))} onError={setError} />
        {ttsModel && (
          <button
            type="button"
            className={`icon-button read-aloud ${readAloud ? "on" : ""}`}
            aria-pressed={readAloud}
            title={
              readAloud
                ? readerState === "idle"
                  ? "Replies are read aloud as they arrive. Click to turn off."
                  : "Reading the reply aloud. Click to stop and turn off."
                : "Read replies aloud as they arrive"
            }
            onClick={toggleReadAloud}
          >
            <Icon name={readAloud && readerState !== "idle" ? "stop" : "volume"} size={18} label="Read replies aloud" />
          </button>
        )}
        {busy ? (
          <button type="button" className="primary" onClick={() => abort.current?.abort()}>
            Stop
          </button>
        ) : (
          <button type="submit" className="primary" disabled={(!input.trim() && !pendingImages.length) || !model}>
            Send
          </button>
        )}
      </form>
    </div>
  );

  const lastIndex = items.length - 1;
  const turns = turnsFrom(items);
  const running = details?.subagents.filter((a) => a.status === "running").length ?? 0;
  const lastItem = items[lastIndex];
  const thinkingNow = busy && lastItem?.kind === "assistant" && !splitThinking(lastItem.content).answer && !!thinkingOf(lastItem.content, lastItem.reasoning);
  let turnIndex = -1;
  const turnOf = items.map((item) => (item.kind === "user" ? ++turnIndex : turnIndex));
  const status = busy ? statusOf(forStatus(items), details?.subagents ?? []) : null;

  useEffect(() => {
    if (!readAloud || !ttsModel) return;
    if (busy && reader.current?.turn !== turnIndex) {
      reader.current?.q.stop();
      reader.current = {
        turn: turnIndex,
        done: false,
        q: new SpeechQueue({ api, model: ttsModel, voice: personaInfo?.voice ?? undefined, onState: setReaderState, onError: setError }),
      };
    }
    const r = reader.current;
    if (!r || r.done || r.turn !== turnIndex) return;
    items.forEach((item, i) => {
      if (item.kind === "assistant" && turnOf[i] === turnIndex) r.q.feed(i, splitThinking(item.content).answer, !busy);
    });
    if (!busy) {
      r.done = true;
      r.q.finish();
    }
  }, [items, busy]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => reader.current?.q.stop(), []);

  function toggleReadAloud() {
    const on = !readAloud;
    setReadAloud(on);
    setPref("readAloud", on ? "on" : "");
    if (!on) {
      reader.current?.q.stop();
      reader.current = null;
    }
  }

  return (
    <div className="chat-area">
    <div className="chat">
      <div className="chat-header">
        {ids.length > 0 && (
          <select
            className="model-select"
            value={model}
            onChange={(e) => {
              setModel(e.target.value);
              setPref("model", e.target.value);
            }}
          >
            <option value={AUTO}>Auto: picks the right model</option>
            {models?.map((m) => (
              <option key={m.id} value={m.id}>
                {m.id}
                {m.tools ? "  · tools" : ""}
              </option>
            ))}
          </select>
        )}
        {personas.length > 0 && (
          <select className="model-select persona-select" aria-label="Persona" value={persona} onChange={(e) => setPersona(e.target.value)}>
            <option value="">Amy</option>
            {personas.map((p) => (
              <option key={p.id} value={p.id}>
                {p.emoji ? `${p.emoji} ` : ""}
                {p.name}
              </option>
            ))}
          </select>
        )}
        {!detailsOpen && (
          <button
            type="button"
            className="icon-button details-toggle"
            onClick={() => showDetails(running ? "subagents" : "memory")}
            title="Details: memory, thought process and sub-agents for this chat"
          >
            <Icon name="panel" size={18} label="Show details" />
            {running > 0 && <span className="tool-status running" aria-label={`${running} sub-agents running`} />}
          </button>
        )}
      </div>

      {loading ? (
        <div className="welcome muted">Loading…</div>
      ) : items.length === 0 ? (
        <div className="welcome">
          <h1>{mode === "agent" ? "What should I build?" : "How can I help?"}</h1>
          {folderName && <p className="muted small">New chat in <Icon name="folder" size={14} /> {folderName}</p>}
          {noModels ? (
            <div className="welcome-card">
              <p>
                You don't have any chat models yet. Amy can check your hardware and suggest models that will run
                well on it.
              </p>
              {onBrowseModels ? (
                <button className="primary" onClick={onBrowseModels}>
                  Find a model for my hardware
                </button>
              ) : (
                <p className="muted">Ask an admin to add a chat model.</p>
              )}
            </div>
          ) : (
            composer
          )}
          {error && <p className="error">{error}</p>}
        </div>
      ) : (
        <>
          <div className="messages">
            {items.map((item, i) =>
              item.kind === "user" ? (
                <UserMessage
                  key={i}
                  api={api}
                  content={item.content}
                  last={turnOf[i] === turnIndex}
                  busy={busy}
                  saved={!!convId.current}
                  onResend={() => void resend(turnOf[i])}
                  onFork={() => void forkFrom(turnOf[i])}
                />
              ) : item.kind === "notice" ? (
                <p key={i} className={`notice muted small ${item.memory ? "memory-note" : ""}`}>
                  {item.memory ? (
                    <button className="link" onClick={() => showDetails("memory")} title="See what Amy remembers from this chat">
                      <Icon name="orbit" size={14} /> {item.text}
                    </button>
                  ) : (
                    item.text
                  )}
                </p>
              ) : item.kind === "assistant" ? (
                <AssistantMessage
                  key={i}
                  api={api}
                  content={item.content}
                  reasoning={item.reasoning}
                  stats={item.stats}
                  ttsModel={ttsModel}
                  voice={personaInfo?.voice ?? undefined}
                  streaming={busy && i === lastIndex}
                  endsTurn={!(busy && turnOf[i] === turnIndex) && endsTurn(items, i)}
                  onShowThinking={() => showDetails("thinking", turnOf[i])}
                />
              ) : (
                <ToolCard key={item.id} api={api} item={item} onDecide={decide} />
              ),
            )}
            {status && (
              <div className="chat-status" role="status">
                <span className="chat-status-dot" aria-hidden="true" />
                {status.opens ? (
                  <button
                    type="button"
                    className="link chat-status-text"
                    onClick={() => (status.opens === "thinking" ? showDetails("thinking", turnIndex) : showDetails("subagents"))}
                    title="See this in Details"
                  >
                    {status.text}…
                  </button>
                ) : (
                  <span className="chat-status-text">{status.text}…</span>
                )}
                {status.detail && <code className="chat-status-detail">{status.detail}</code>}
              </div>
            )}
            {error && <p className="error">{error}</p>}
            <div ref={bottom} />
          </div>
          <div className="composer-dock">{composer}</div>
        </>
      )}
    </div>
    {detailsOpen && (
      <>
        <div className="details-scrim" onClick={hideDetails} />
        <ChatDetails
          details={details}
          turns={turns}
          thinkingNow={thinkingNow}
          focus={focus}
          onClose={hideDetails}
          onForget={(id) => void forget(id)}
          onOpenMemory={onOpenMemory}
        />
      </>
    )}
    </div>
  );
}

/** Split out <think>…</think> blocks that some models emit inline. */
function splitThinking(content: string): { thinking: string; answer: string } {
  const match = content.match(/^\s*<think>([\s\S]*?)(<\/think>|$)([\s\S]*)$/);
  if (!match) return { thinking: "", answer: content };
  return { thinking: match[1].trim(), answer: match[3].trimStart() };
}

/** Everything a reply thought: streamed reasoning plus any inline <think> block. */
function thinkingOf(content: string, reasoning: string): string {
  return [reasoning, splitThinking(content).thinking].filter(Boolean).join("\n").trim();
}

function AssistantMessage({
  api,
  content,
  reasoning,
  stats,
  ttsModel,
  voice,
  streaming,
  endsTurn,
  onShowThinking,
}: {
  api: Api;
  content: string;
  reasoning: string;
  ttsModel?: string;
  voice?: string;
  streaming: boolean;
  /** Nothing (no tool use, no reply) came after it in its turn, and the turn is over. */
  endsTurn: boolean;
  stats?: ReplyStats;
  onShowThinking: () => void;
}) {
  const thinking = thinkingOf(content, reasoning);
  const answer = splitThinking(content).answer;

  const link = thinking && (
    <button type="button" className="link thinking-link" onClick={onShowThinking} title="Read the thought process in Details">
      Thought process
    </button>
  );
  if (thinking && !answer) {
    return (
      <div className="msg-thinking">
        {link}
        {endsTurn && (
          <span className="muted small"> · No reply was written, only thoughts (they may hold a question for you). Resend to try again.</span>
        )}
      </div>
    );
  }

  return (
    <div className="msg assistant">
      {link}
      {answer && (
        <div className="markdown">
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ pre: (p) => <MarkdownPre {...p} drawDiagrams={!streaming} /> }}>{answer}</ReactMarkdown>
        </div>
      )}
      {answer && !streaming && (ttsModel || stats) && (
        <div className="msg-actions">
          {ttsModel && <SpeakButton api={api} model={ttsModel} text={speakable(answer)} voice={voice} />}
          {stats && <ReplyDetails stats={stats} />}
        </div>
      )}
    </div>
  );
}

function UserMessage({
  api,
  content,
  last,
  busy,
  saved,
  onResend,
  onFork,
}: {
  api: Api;
  content: string;
  /** The latest message: it can be sent again. Earlier ones can start a new chat. */
  last: boolean;
  busy: boolean;
  saved: boolean;
  onResend: () => void;
  onFork: () => void;
}) {
  const ids = attachedIds(content);
  const text = content.replace(ATTACHED, "").trim();
  return (
    <div className={`user-turn${last ? " latest" : ""}`}>
      <div className="msg user">
        {ids.length > 0 && (
          <div className="user-attachments">
            {ids.map((id) => (
              <ImageView key={id} api={api} id={id} alt="Attached image" />
            ))}
          </div>
        )}
        {text}
      </div>
      {!busy && (last || saved) && (
        <div className="user-actions">
          {last ? (
            <button className="link small" onClick={onResend} title="Send this message again (its reply, if any, is replaced)">
              Resend
            </button>
          ) : (
            <button className="link small" onClick={onFork} title="Open a copy of this chat up to here, to take it another way">
              New chat from here
            </button>
          )}
        </div>
      )}
    </div>
  );
}

type RuleChoice = { index: number; scope: "workspace" | "global" };

function ToolCard({
  api,
  item,
  onDecide,
}: {
  api: Api;
  item: Extract<Item, { kind: "tool" }>;
  onDecide: (id: string, approve: boolean, always?: boolean, rule?: RuleChoice) => void;
}) {
  const media = MEDIA_TOOLS.has(item.name);
  const args = typeof item.args === "object" ? item.args : {};
  const preview =
    item.name === "write_file"
      ? String(args.content ?? "")
      : item.name === "edit_file"
        ? `- ${String(args.old_text ?? "").split("\n").join("\n- ")}\n+ ${String(args.new_text ?? "").split("\n").join("\n+ ")}`
        : "";
  const awaiting = item.status === "awaiting";
  const command = item.name === "run_command" ? String(args.command ?? "") : "";
  const path = FILE_TOOLS.has(item.name) ? String(args.path ?? "") : "";
  const offers = item.offers ?? [];
  const [choosing, setChoosing] = useState(false);
  const [scope, setScope] = useState<"workspace" | "global">(item.workspace ? "workspace" : "global");

  return (
    <div className={`tool-card ${item.status} ${media ? "media-tool" : ""}`}>
      <details open={awaiting}>
        <summary>
          <span className={`tool-status ${item.status}`} aria-label={item.status} />
          <span className="tool-label">{toolLabel(item.name)}</span>
          {item.summary && <code className="tool-summary">{item.summary}</code>}
          {awaiting && <span className="tool-waiting">needs approval</span>}
          {item.allowedBy && (
            <span className="tool-allowed muted" title={`Allowed without asking by your rule: ${item.allowedBy}`}>
              always allowed
            </span>
          )}
          {media && item.status === "running" && <span className="tool-waiting muted">working…</span>}
        </summary>
        {awaiting && (command || path || item.workspace) && (
          <div className="tool-where">
            {command && <pre className="tool-command">{command}</pre>}
            <p className="muted small">
              {path && (
                <>
                  File <code>{path}</code>{" "}
                </>
              )}
              {item.workspace ? (
                <>
                  in workspace <code>{item.workspace}</code>
                </>
              ) : (
                command && "in this chat's workspace"
              )}
            </p>
          </div>
        )}
        {awaiting && item.risks && item.risks.length > 0 && (
          <ul className="tool-risks small">
            {item.risks.map((r) => (
              <li key={r}>{r}: check it carefully, this can't be always-allowed.</li>
            ))}
          </ul>
        )}
        {item.allowedBy && <p className="muted small tool-rule-note">Allowed by your rule: {item.allowedBy}</p>}
        {preview && <pre className="tool-preview">{preview.length > 4000 ? `${preview.slice(0, 4000)}\n…` : preview}</pre>}
        {item.output != null && <pre className="tool-output">{item.output}</pre>}
        {typeof item.args === "string" && <pre className="tool-output">{item.args}</pre>}
      </details>
      {item.attachments?.map((a, i) => (
        <div key={i} className="tool-media">
          <AttachmentView api={api} attachment={a} />
        </div>
      ))}
      {awaiting && (
        <div className="tool-actions">
          <button className="primary" onClick={() => onDecide(item.id, true)}>
            Approve
          </button>
          {offers.length > 0 && (
            <button className="secondary" aria-expanded={choosing} onClick={() => setChoosing(!choosing)}>
              Always allow…
            </button>
          )}
          <button className="secondary" onClick={() => onDecide(item.id, true, true)}>
            Approve all in this run
          </button>
          <button className="link danger" onClick={() => onDecide(item.id, false)}>
            Deny
          </button>
        </div>
      )}
      {awaiting && choosing && (
        <div className="tool-rules">
          <p className="muted small">Approve this, and from now on don't ask for:</p>
          {offers.map((o, i) => (
            <button
              key={o.label}
              className="secondary tool-rule"
              disabled={o.workspace_only && !item.workspace}
              onClick={() => onDecide(item.id, true, false, { index: i, scope: o.workspace_only ? "workspace" : scope })}
            >
              <RuleLabel text={o.label} />
            </button>
          ))}
          {offers.some((o) => !o.workspace_only) && (
            <div className="tool-rule-scope small" role="radiogroup" aria-label="Where the rule applies">
              <label>
                <input
                  type="radio"
                  checked={scope === "workspace"}
                  disabled={!item.workspace}
                  onChange={() => setScope("workspace")}
                />{" "}
                Only in {item.workspace ? <code>{item.workspace}</code> : "this workspace"}
              </label>
              <label>
                <input type="radio" checked={scope === "global"} onChange={() => setScope("global")} /> Everywhere
              </label>
            </div>
          )}
          {command && (
            <p className="muted small">
              A command runs without asking only when every part of it is allowed. Deleting files, sudo, force-pushes
              and commands run inside other commands always ask. Manage rules in Rules.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

/** "Always allow `git clone`" with the backticked part as code. */
export function RuleLabel({ text }: { text: string }) {
  const parts = text.split("`");
  return (
    <>
      {parts.map((part, i) => (i % 2 ? <code key={i}>{part}</code> : <span key={i}>{part}</span>))}
    </>
  );
}

function WorkspacePicker({
  api,
  value,
  workspaces,
  disabled,
  onChange,
  onCreated,
}: {
  api: Api;
  value: string;
  workspaces: WorkspaceInfo[] | null;
  disabled: boolean;
  onChange: (name: string) => void;
  onCreated: (name: string) => Promise<void>;
}) {
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [gitUrl, setGitUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function create() {
    setBusy(true);
    setError("");
    try {
      const derived = name.trim() || workspaceNameFrom(gitUrl);
      await api.createWorkspace(derived, gitUrl.trim() || undefined);
      await onCreated(derived);
      setCreating(false);
      setName("");
      setGitUrl("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <span className="workspace-picker">
      <select
        value={value !== "scratch" && workspaces?.some((w) => w.name === value) ? value : ""}
        disabled={disabled}
        onChange={(e) => (e.target.value === "__new" ? setCreating(true) : onChange(e.target.value))}
        aria-label="Workspace"
      >
        <option value="">Scratch (default)</option>
        {workspaces?.filter((w) => w.name !== "scratch").map((w) => (
          <option key={w.name} value={w.name}>
            {w.name}
            {w.git?.branch ? ` (${w.git.branch}${w.git.changes ? `, ${w.git.changes} changed` : ""})` : ""}
          </option>
        ))}
        <option value="__new">+ New workspace…</option>
      </select>
      {creating && (
        <div className="workspace-form card" onKeyDown={(e) => e.key === "Escape" && setCreating(false)}>
          <strong>New workspace</strong>
          <input
            autoFocus
            placeholder="Git repo, or a GitHub org/user to clone all its repos (optional)"
            value={gitUrl}
            onChange={(e) => setGitUrl(e.target.value)}
          />
          <input placeholder="Name (defaults to the repo or org name)" value={name} onChange={(e) => setName(e.target.value)} />
          {error && <p className="error small">{error}</p>}
          <div className="row-actions start">
            <button className="primary" disabled={busy || (!name.trim() && !gitUrl.trim())} onClick={create}>
              {busy ? (gitUrl ? "Cloning…" : "Creating…") : "Create"}
            </button>
            <button className="link" onClick={() => setCreating(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </span>
  );
}

function SpeakButton({ api, model, text, voice }: { api: Api; model: string; text: string; voice?: string }) {
  const [state, setState] = useState<SpeechState>("idle");
  const [error, setError] = useState("");
  const reader = useRef<SpeechQueue | null>(null);

  useEffect(() => () => reader.current?.stop(), []);

  function toggle() {
    if (state !== "idle") {
      reader.current?.stop();
      return;
    }
    setError("");
    const q = new SpeechQueue({ api, model, voice, onState: setState, onError: setError });
    reader.current = q;
    q.add(text);
    q.finish();
  }

  return (
    <>
    <button className="icon-button" onClick={toggle} title={state === "idle" ? "Read aloud" : "Stop reading"}>
      {state === "loading" ? (
        <>
          <Icon name="stop" size={14} /> Starting…
        </>
      ) : state === "playing" ? (
        <>
          <Icon name="stop" size={14} /> Stop
        </>
      ) : (
        <>
          <Icon name="volume" size={14} /> Read aloud
        </>
      )}
    </button>
    {error && <span className="error small speak-error">Couldn't read this aloud: {error}</span>}
    </>
  );
}

function MicButton({
  api,
  model,
  onText,
  onError,
}: {
  api: Api;
  model?: string;
  onText: (text: string) => void;
  onError: (msg: string) => void;
}) {
  const { recording, start, stop } = useRecorder();
  const [transcribing, setTranscribing] = useState(false);
  const available = canRecord();

  async function toggle() {
    if (!model) {
      onError("Dictation needs a speech-to-text model. Install Whisper from Models (Transcription), then the mic works here.");
      return;
    }
    if (!available) {
      onError(
        "Browsers only allow the microphone on secure pages (HTTPS or localhost), and this page is plain HTTP. " +
          "Open Amy through HTTPS (a reverse proxy or Tailscale), or in Chrome allow this address at " +
          "chrome://flags/#unsafely-treat-insecure-origin-as-secure. You can also attach a recording with the paperclip.",
      );
      return;
    }
    if (!recording) {
      try {
        await start();
      } catch {
        onError("Couldn't access the microphone.");
      }
      return;
    }
    const blob = await stop();
    if (!blob) return;
    setTranscribing(true);
    try {
      const text = await api.transcribe(model, blob, `dictation.${extensionFor(blob)}`);
      if (text) onText(text);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setTranscribing(false);
    }
  }

  return (
    <button
      type="button"
      className={`icon-button mic ${recording ? "recording" : ""}`}
      disabled={transcribing}
      title={
        !model
          ? "Dictate (install a speech-to-text model first)"
          : available
            ? recording
              ? "Stop and transcribe"
              : "Dictate"
            : "Microphone access needs HTTPS (or localhost)"
      }
      onClick={toggle}
    >
      {transcribing ? (
        "…"
      ) : recording ? (
        <>
          <Icon name="stop" size={14} /> Stop
        </>
      ) : (
        <Icon name="mic" size={18} label="Dictate" />
      )}
    </button>
  );
}

const secs = (ms: number | null) => (ms === null ? "" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`);

/** Quick details under a reply: model, speed and time; click for the rest. */
function ReplyDetails({ stats }: { stats: ReplyStats }) {
  const [open, setOpen] = useState(false);
  const est = stats.estimated ? "~" : "";
  const quick = [
    stats.model.split("/").pop(),
    stats.tokens_per_sec !== null && `${est}${stats.tokens_per_sec} tok/s`,
    stats.duration_ms !== null && secs(stats.duration_ms),
  ].filter(Boolean);
  return (
    <span className="reply-details">
      <button type="button" className="link small muted" onClick={() => setOpen((o) => !o)} title="Details of this reply">
        {quick.join(" · ")}
      </button>
      {open && (
        <dl className="reply-details-card">
          <dt>Model</dt>
          <dd>{stats.model}</dd>
          <dt>Speed</dt>
          <dd>{stats.tokens_per_sec !== null ? `${est}${stats.tokens_per_sec} tokens/s` : "–"}</dd>
          <dt>First token after</dt>
          <dd>{secs(stats.ttft_ms) || "–"}</dd>
          {stats.thinking_ms !== null && (
            <>
              <dt>Thinking</dt>
              <dd>{secs(stats.thinking_ms)}</dd>
            </>
          )}
          <dt>Total time</dt>
          <dd>{secs(stats.duration_ms) || "–"}</dd>
          <dt>Tokens out / in</dt>
          <dd>
            {est}
            {stats.output_tokens.toLocaleString()} / {est}
            {stats.input_tokens.toLocaleString()}
          </dd>
          {!!stats.tool_calls && (
            <>
              <dt>Tool calls</dt>
              <dd>{stats.tool_calls}</dd>
            </>
          )}
          {stats.estimated && <dd className="muted small full">~ estimated: this model server doesn't report token counts.</dd>}
        </dl>
      )}
    </span>
  );
}

/** Default workspace name: the repo name, or the owner for a GitHub org/user link. */
function workspaceNameFrom(url: string): string {
  const parts = url
    .trim()
    .replace(/\/repositories\/?$/, "")
    .replace(/\/+$/, "")
    .split(/[/:]/)
    .filter(Boolean);
  return (parts.pop() ?? "").replace(/\.git$/, "");
}
