import { confirmDialog } from "@amy-workspaice/suite/dialog";
import { ConnectedApps } from "./ConnectedApps";
import { PluginHooks } from "./PluginHooks";
import { ApiKeys, Providers } from "./AccessSettings";
import { useEffect, useState } from "react";
import { Api, getPref, setPref, type AppSettings, type SearchInfo, type SearchTest } from "../api";
import { SuiteThemeNote, useSuiteTheme } from "@amy-workspaice/suite/theme";
import { MIC_PREF, SPEAKER_PREF, canChooseSpeaker, useAudioDevices, useDevicePref } from "../devices";
import { canRecord } from "../recorder";

type Props = { api: Api; onChanged?: () => void; onSignOut: () => void; onOpenVoices?: () => void };

type Theme = "dark" | "light" | "system";

function applyTheme(theme: Theme) {
  if (theme === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
}

export function SettingsView({ api, onChanged, onSignOut, onOpenVoices }: Props) {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .settings()
      .then(setSettings)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [api]);

  if (!settings) {
    return <div className="page">{error ? <p className="error">{error}</p> : <p className="muted">Loading…</p>}</div>;
  }

  return (
    <div className="page settings">
      <h1>Settings</h1>

      <HuggingFace
        api={api}
        status={settings.huggingface}
        onChange={(huggingface) => {
          setSettings({ ...settings, huggingface });
          onChanged?.();
        }}
      />

      <Providers api={api} onChanged={onChanged} />

      <DefaultModels
        api={api}
        models={settings.models}
        onChange={(models) => setSettings({ ...settings, models })}
      />

      <ContextLength api={api} info={settings.context} onChange={(context) => setSettings({ ...settings, context })} />

      <Devices onOpenVoices={onOpenVoices} />

      <ConnectedApps api={api} />

      <PluginHooks api={api} />

      <section className="card setting">
        <div className="setting-head">
          <h2>Web access</h2>
          <label className="switch">
            <input
              type="checkbox"
              checked={settings.web_access}
              onChange={async (e) => {
                const enabled = e.target.checked;
                try {
                  await api.saveWebAccess(enabled);
                  setSettings({ ...settings, web_access: enabled });
                } catch (err) {
                  setError(err instanceof Error ? err.message : String(err));
                }
              }}
            />
            {settings.web_access ? "On" : "Off"}
          </label>
        </div>
        <p className="muted small">
          When on, chat models can search the web and read pages whenever a question needs current information.
          Searches are tried with these providers, in order:
        </p>
        <ol className="providers">
          {settings.search.providers.map((p) => (
            <li key={p}>
              {p === "searxng"
                ? settings.search.searxng_url || settings.search.env_searxng_url
                  ? `SearXNG (yours, ${settings.search.searxng_url || settings.search.env_searxng_url})`
                  : "SearXNG (built in, private; asks Bing, Yahoo, DuckDuckGo and others at once)"
                : p === "brave"
                  ? "Brave Search API"
                  : "DuckDuckGo (fallback; can stop working when their page changes)"}
            </li>
          ))}
        </ol>
        <SearchSettings api={api} info={settings.search} onChange={(search) => setSettings({ ...settings, search })} />
      </section>

      <Appearance />

      <ApiKeys api={api} onSignOut={onSignOut} />

      <section className="card setting">
        <h2>About</h2>
        <p className="muted small">
          Amy-WorkspAIce AI Platform v{settings.version} ·{" "}
          <a href="https://github.com/Amy-WorkspAIce/ai-platform" target="_blank" rel="noreferrer">
            GitHub
          </a>{" "}
          ·{" "}
          <a href="https://github.com/Amy-WorkspAIce/ai-platform/blob/main/docs/configuration.md" target="_blank" rel="noreferrer">
            Configuration reference
          </a>
        </p>
      </section>
    </div>
  );
}

function Appearance() {
  const [theme, setTheme] = useState<Theme>(() => (getPref("theme") as Theme) || "dark");
  const suite = useSuiteTheme();
  const choose = (t: Theme) => {
    setTheme(t);
    setPref("theme", t);
    applyTheme(t);
  };
  return (
    <section className="card setting">
      <h2>Appearance</h2>
      {suite ? (
        <SuiteThemeNote suite={suite} />
      ) : (
        <div className="segmented" role="radiogroup" aria-label="Theme">
          {(["dark", "light", "system"] as Theme[]).map((t) => (
            <button key={t} role="radio" aria-checked={theme === t} className={theme === t ? "active" : ""} onClick={() => choose(t)}>
              {t === "system" ? "Match system" : t[0].toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
      )}
      <p className="muted small">Dark is the default. This is saved in this browser only.</p>
    </section>
  );
}

function HuggingFace({
  api,
  status,
  onChange,
}: {
  api: Api;
  status: AppSettings["huggingface"];
  onChange: (s: AppSettings["huggingface"]) => void;
}) {
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function save() {
    setBusy(true);
    setError("");
    try {
      onChange(await api.saveHfToken(token.trim()));
      setToken("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (!(await confirmDialog({ title: "Remove the Hugging Face token?", text: "Gated models you've installed keep working.", ok: "Remove", danger: true }))) return;
    setBusy(true);
    try {
      onChange(await api.clearHfToken());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card setting">
      <div className="setting-head">
        <h2>Hugging Face</h2>
        {status.token_set ? <span className="tag tools">Connected</span> : <span className="tag">Not connected</span>}
      </div>
      <p className="muted small">
        Some models (e.g. FLUX.1 [dev], Stable Diffusion 3.5) are <em>gated</em>: you accept their license on Hugging
        Face, and Amy downloads them with your token. Without one, they show <strong>Requires Hugging Face token</strong>{" "}
        instead of Install.
      </p>
      {status.token_set ? (
        <div className="hf-connected">
          <span>
            {status.username ? (
              <>
                Connected as <strong>@{status.username}</strong>
              </>
            ) : (
              "Token set"
            )}
            {status.source === "env" && <span className="muted small"> (from AMY_HF_TOKEN; edit it in the container settings)</span>}
          </span>
          {status.source !== "env" && (
            <button className="link danger" disabled={busy} onClick={remove}>
              Remove
            </button>
          )}
        </div>
      ) : (
        <form
          className="token-form"
          onSubmit={(e) => {
            e.preventDefault();
            if (token.trim()) void save();
          }}
        >
          <input
            type="password"
            autoComplete="off"
            placeholder="hf_…"
            value={token}
            onChange={(e) => setToken(e.target.value)}
          />
          <button className="primary" disabled={busy || !token.trim()}>
            {busy ? "Checking…" : "Save"}
          </button>
        </form>
      )}
      {error && <p className="error small">{error}</p>}
      <p className="muted small">
        Create a <strong>Read</strong> token at{" "}
        <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">
          huggingface.co/settings/tokens
        </a>
        . It's stored on your server only (in <code>/data/secrets</code>) and used just for downloading models.
      </p>
    </section>
  );
}


const CAPABILITY_LABEL: Record<string, { title: string; hint: string }> = {
  chat: { title: "Chat", hint: "Answers everyday questions when the chat box is on Auto." },
  coding: { title: "Coding", hint: "Used on Auto for workspace tasks and questions about code." },
  image: { title: "Images", hint: "Used when you ask chat to create or edit an image." },
  video: { title: "Video", hint: "Used when you ask chat for a video clip." },
  speech: { title: "Voice (text to speech)", hint: "Used for read-aloud and when chat speaks." },
  transcription: { title: "Transcription (speech to text)", hint: "Used for dictation and attached audio." },
};

function DefaultModels({
  api,
  models,
  onChange,
}: {
  api: Api;
  models: AppSettings["models"];
  onChange: (m: AppSettings["models"]) => void;
}) {
  const [error, setError] = useState("");

  async function choose(capability: string, value: string) {
    setError("");
    try {
      onChange(await api.saveModelDefault(capability, value || null));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="card setting">
      <h2>Models</h2>
      <p className="muted small">
        With the chat box on <strong>Auto</strong>, Amy sends each message to the right model and hands work off to the
        others. <strong>Best installed</strong> picks the most capable installed model that runs well on your hardware, so
        you don't need to change anything here unless you want a specific one.
      </p>
      <div className="model-defaults">
        {(Object.keys(CAPABILITY_LABEL) as (keyof AppSettings["models"])[]).map((cap) => {
          const choice = models[cap];
          const best = choice.installed.find((m) => m.id === choice.best);
          return (
            <label key={cap} className="model-default">
              <span>
                <strong>{CAPABILITY_LABEL[cap].title}</strong>
                <span className="muted small"> · {CAPABILITY_LABEL[cap].hint}</span>
              </span>
              {choice.installed.length === 0 ? (
                <span className="muted small">None installed (install one from Models)</span>
              ) : (
                <select value={choice.pinned ?? ""} onChange={(e) => void choose(cap, e.target.value)}>
                  <option value="">Best installed{best ? ` (${best.name})` : ""}</option>
                  {choice.installed.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              )}
            </label>
          );
        })}
      </div>
      {error && <p className="error small">{error}</p>}
    </section>
  );
}

function SearchSettings({ api, info, onChange }: { api: Api; info: SearchInfo; onChange: (s: SearchInfo) => void }) {
  const [url, setUrl] = useState(info.searxng_url ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [test, setTest] = useState<SearchTest | null>(null);

  async function save(value: string | null) {
    setBusy(true);
    setError("");
    setTest(null);
    try {
      const r = await api.saveSearxng(value);
      onChange(r);
      setUrl(r.searxng_url ?? "");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runTest() {
    setBusy(true);
    setError("");
    try {
      setTest(await api.testSearch("weather forecast"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const dirty = url.trim().replace(/\/+$/, "") !== (info.searxng_url ?? "");
  return (
    <>
      <p className="muted small">
        <strong>Your own SearXNG</strong> (optional): its address, with JSON output turned on in its settings
        (<code>search.formats: [html, json]</code>).
        {info.env_searxng_url ? ` It replaces ${info.env_searxng_url} from AMY_SEARXNG_URL.` : ""}
      </p>
      <form
        className="token-form"
        onSubmit={(e) => {
          e.preventDefault();
          if (dirty) void save(url.trim() || null);
        }}
      >
        <input
          type="url"
          aria-label="SearXNG address"
          value={url}
          placeholder={info.env_searxng_url || "http://192.168.1.20:8888"}
          onChange={(e) => setUrl(e.target.value)}
          disabled={busy}
        />
        <button className="primary" disabled={busy || !dirty}>
          Save
        </button>
        {info.searxng_url && (
          <button type="button" disabled={busy} onClick={() => void save(null)}>
            Use the default
          </button>
        )}
        <button type="button" disabled={busy} onClick={() => void runTest()}>
          {busy ? "Searching…" : "Test search"}
        </button>
      </form>
      {test &&
        (test.ok ? (
          <p className="ok small">
            {test.results.length
              ? `Works: ${test.results.length} results from ${test.provider}.`
              : `${test.provider} answered but found nothing.`}
            {test.skipped?.length ? ` Skipped: ${test.skipped.join("; ")}` : ""}
          </p>
        ) : (
          <p className="error small">{test.error}</p>
        ))}
      {error && <p className="error small">{error}</p>}
      <p className="muted small">
        A Brave Search API key can be added with <code>AMY_BRAVE_API_KEY</code>.
      </p>
    </>
  );
}

const k = (n: number) => (n >= 1024 ? `${Math.round(n / 1024)}k` : String(n));

function ContextLength({ api, info, onChange }: { api: Api; info: AppSettings["context"]; onChange: (c: AppSettings["context"]) => void }) {
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const limits = Object.entries(info.model_limits);
  const smallest = limits.length ? Math.min(...limits.map(([, v]) => v)) : null;

  async function choose(value: string) {
    setBusy(true);
    setError("");
    setNote("");
    try {
      const r = await api.saveContextLength(value ? Number(value) : null);
      onChange(r);
      setNote(
        r.ollama
          ? "Saved. It applies from the next message; the model reloads once (a few seconds)."
          : "Saved. Amy now plans chats for this size; set the same length on your model server.",
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card setting">
      <h2>Context length</h2>
      <p className="muted small">
        How much a model reads at once (tokens): Amy's instructions, the tools of the apps it's using, and the conversation.
        Longer lets chats and connected apps fit, but uses more GPU memory and is slower to start. Long chats are condensed
        to fit either way.
      </p>
      <label className="model-default">
        <span>
          <strong>Context window</strong>
          <span className="muted small"> · now {k(info.tokens)} tokens</span>
        </span>
        <select value={info.chosen ?? ""} disabled={busy} onChange={(e) => void choose(e.target.value)}>
          <option value="">Default ({k(info.default)})</option>
          {info.choices.map((c) => (
            <option key={c} value={c}>
              {k(c)}
              {smallest && c > smallest ? " (more than some models support)" : ""}
            </option>
          ))}
        </select>
      </label>
      {limits.length > 0 && (
        <p className="muted small">
          Models support up to: {limits.map(([m, v]) => `${m} ${k(v)}`).join(" · ")}. A model given more than it supports uses its own maximum.
        </p>
      )}
      {note && <p className="ok small">{note}</p>}
      {error && <p className="error small">{error}</p>}
    </section>
  );
}

function Devices({ onOpenVoices }: { onOpenVoices?: () => void }) {
  const [error, setError] = useState("");
  const devices = useAudioDevices();
  const [mic, setMic] = useDevicePref(MIC_PREF);
  const [speaker, setSpeaker] = useDevicePref(SPEAKER_PREF);

  return (
    <section className="card setting">
      <h2>Microphone and speakers</h2>
      {onOpenVoices && (
        <p className="muted small">
          Looking for voices?{" "}
          <button className="link" onClick={onOpenVoices}>
            They're on the Voices page
          </button>
        </p>
      )}
      {!devices.supported ? (
        <p className="muted small">
          This browser can't list audio devices here (it needs HTTPS), so it uses the system defaults.
        </p>
      ) : (
        <>
          <div className="model-defaults">
            <label className="model-default">
              <span>
                <strong>Microphone</strong>
                <span className="muted small"> · for dictation</span>
              </span>
              <select value={mic} onChange={(e) => setMic(e.target.value)}>
                <option value="">System default</option>
                {devices.mics
                  .filter((d) => d.deviceId && d.deviceId !== "default")
                  .map((d, i) => (
                    <option key={d.deviceId} value={d.deviceId}>
                      {d.label || `Microphone ${i + 1}`}
                    </option>
                  ))}
              </select>
            </label>
            <label className="model-default">
              <span>
                <strong>Speakers</strong>
                <span className="muted small"> · for read-aloud and audio</span>
              </span>
              {canChooseSpeaker() ? (
                <select value={speaker} onChange={(e) => setSpeaker(e.target.value)}>
                  <option value="">System default</option>
                  {devices.speakers
                    .filter((d) => d.deviceId && d.deviceId !== "default")
                    .map((d, i) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label || `Speakers ${i + 1}`}
                      </option>
                    ))}
                </select>
              ) : (
                <span className="muted small">This browser always uses the system output.</span>
              )}
            </label>
          </div>
          {!devices.labelled && canRecord() && (
            <p className="muted small">
              Browsers hide device names until you allow the microphone.{" "}
              <button className="link" onClick={() => devices.ask().catch(() => setError("Microphone access was blocked."))}>
                Allow and show names
              </button>
            </p>
          )}
          <p className="muted small">Saved in this browser only, since each device has its own hardware.</p>
        </>
      )}
      {!canRecord() && (
        <p className="muted small">
          The microphone only works on secure pages (HTTPS or localhost), and this page is plain HTTP. Open Amy through
          HTTPS (a reverse proxy or Tailscale) to dictate from this browser; attaching a recording works either way.
        </p>
      )}
      {error && <p className="error small">{error}</p>}
    </section>
  );
}
