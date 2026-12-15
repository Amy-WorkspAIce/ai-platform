import { useEffect, useState } from "react";
import type { Api, ApiKeyInfo, ApiKeyList, ApiKeyScope, ProviderInfo, ProviderTest } from "../api";

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const when = (t: number | null) => (t ? new Date(t * 1000).toLocaleString() : "never");

/** Extra API keys for other tools: named, shown once, revocable. */
const SCOPE_TEXT: Record<ApiKeyInfo["scope"], string> = {
  openai: "OpenAI-compatible API only",
  full: "full access",
  read: "read-only: status, models, providers, connectors",
  "read-chats": "read-only, including chats and memory",
  hub: "hub service account",
};

export function ApiKeys({ api, onSignOut }: { api: Api; onSignOut: () => void }) {
  const [list, setList] = useState<ApiKeyList | null>(null);
  const [name, setName] = useState("");
  const [scope, setScope] = useState<ApiKeyScope>("openai");
  const [made, setMade] = useState<{ key: string; record: ApiKeyInfo } | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");

  const load = () =>
    api
      .apiKeys()
      .then(setList)
      .catch((e) => setError(errorText(e)));
  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api]);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      setMade(await api.createApiKey(name.trim(), scope));
      setCopied(false);
      setName("");
      await load();
    } catch (err) {
      setError(errorText(err));
    }
  }

  async function revoke(k: ApiKeyInfo) {
    try {
      await api.revokeApiKey(k.id);
      if (made?.record.id === k.id) setMade(null);
      await load();
    } catch (err) {
      setError(errorText(err));
    }
  }

  return (
    <section className="card setting">
      <h2>API keys</h2>
      <p className="muted small">
        The <strong>main key</strong> ({list?.main.source === "env" ? <code>AMY_API_KEY</code> : <code>/data/secrets/api_key</code>})
        is the one the hub gives the other apps; it can't be revoked here. Give every other tool (a coding assistant, Open
        WebUI, a script) a key of its own, so you can revoke it without breaking the rest.{" "}
        {list?.you && list.you !== "main" && (
          <>
            This browser is using the key <strong>{list.you}</strong>.
          </>
        )}
      </p>

      {made && (
        <div className="notice-box">
          <p className="small">
            <strong>{made.record.name}</strong>: copy the key now. It isn't stored and won't be shown again.
          </p>
          <div className="key-reveal">
            <code>{made.key}</code>
            <button
              className="secondary"
              onClick={() =>
                navigator.clipboard
                  .writeText(made.key)
                  .then(() => setCopied(true))
                  .catch(() => setError("Couldn't copy; select the key and copy it."))
              }
            >
              {copied ? "Copied" : "Copy"}
            </button>
            <button className="link" onClick={() => setMade(null)}>
              Done
            </button>
          </div>
        </div>
      )}

      {list && list.keys.length > 0 && (
        <ul className="allow-list">
          {list.keys.map((k) => (
            <li key={k.id}>
              <span>
                <strong>{k.name}</strong> <code className="muted">{k.hint}</code>
                <span className="muted small">
                  {" "}
                  · {k.scope === "hub" && k.scopes ? (k.scopes.length ? k.scopes.join(", ") : "no scopes") : SCOPE_TEXT[k.scope]} · last used {when(k.last_used_at)}
                </span>
              </span>
              {k.source === "hub" ? (
                <span className="muted small" title="Hub service accounts are managed in the hub (Service accounts)">
                  managed in the hub
                </span>
              ) : (
                <button className="link danger small" onClick={() => void revoke(k)}>
                  Revoke
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      <form className="inline-form" onSubmit={create}>
        <input
          type="text"
          placeholder="Name, e.g. Open WebUI"
          value={name}
          maxLength={60}
          onChange={(e) => setName(e.target.value)}
          aria-label="Key name"
        />
        <select value={scope} onChange={(e) => setScope(e.target.value as ApiKeyScope)} aria-label="What the key can do">
          <option value="openai">OpenAI-compatible API only (/v1)</option>
          <option value="full">Full access (like the main key)</option>
        </select>
        <button className="primary" disabled={!name.trim()}>
          Create key
        </button>
      </form>
      {error && <p className="error small">{error}</p>}
      <div>
        <button className="secondary" onClick={onSignOut}>
          Sign out of this browser
        </button>
      </div>
    </section>
  );
}

const PRESETS: { label: string; name: string; url: string; key: boolean }[] = [
  { label: "OpenAI", name: "openai", url: "https://api.openai.com/v1", key: true },
  { label: "OpenRouter", name: "openrouter", url: "https://openrouter.ai/api/v1", key: true },
  { label: "Groq", name: "groq", url: "https://api.groq.com/openai/v1", key: true },
  { label: "Mistral", name: "mistral", url: "https://api.mistral.ai/v1", key: true },
  { label: "Together", name: "together", url: "https://api.together.xyz/v1", key: true },
  { label: "LM Studio", name: "lmstudio", url: "http://<computer>:1234/v1", key: false },
  { label: "llama.cpp server", name: "llamacpp", url: "http://<computer>:8080/v1", key: false },
  { label: "vLLM", name: "vllm", url: "http://<computer>:8000/v1", key: false },
  { label: "Another Ollama", name: "ollama2", url: "http://<computer>:11434/v1", key: false },
];

/** Model providers: Ollama and env providers (read-only), plus ones added here. */
export function Providers({ api, onChanged }: { api: Api; onChanged?: () => void }) {
  const [providers, setProviders] = useState<ProviderInfo[] | null>(null);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState({ name: "", base_url: "", api_key: "" });
  const [failed, setFailed] = useState(false);
  const [tests, setTests] = useState<Record<string, ProviderTest | "testing">>({});
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .providers()
      .then(setProviders)
      .catch((e) => setError(errorText(e)));
  }, [api]);

  async function add(skipTest: boolean) {
    setError("");
    try {
      const res = await api.addProvider({ ...form, api_key: form.api_key || undefined, skip_test: skipTest });
      setProviders(res.providers);
      if (res.test) setTests({ ...tests, [form.name]: res.test });
      setForm({ name: "", base_url: "", api_key: "" });
      setAdding(false);
      setFailed(false);
      onChanged?.();
    } catch (e) {
      setError(errorText(e));
      setFailed(true);
    }
  }

  async function test(name: string) {
    setTests((t) => ({ ...t, [name]: "testing" }));
    try {
      const result = await api.testProvider(name);
      setTests((t) => ({ ...t, [name]: result }));
    } catch (e) {
      setTests((t) => ({ ...t, [name]: { ok: false, error: errorText(e) } }));
    }
  }

  async function change(fn: () => Promise<ProviderInfo[] | void>) {
    setError("");
    try {
      const next = await fn();
      setProviders(next ?? (await api.providers()));
      onChanged?.();
    } catch (e) {
      setError(errorText(e));
    }
  }

  return (
    <section className="card setting">
      <h2>Providers</h2>
      <p className="muted small">
        Where models come from. Anything that speaks the OpenAI API works: hosted services, or LM Studio, llama.cpp or
        vLLM on another computer. Models show up as <code>provider/model</code>. Keys are stored on the server
        (<code>/data/secrets/providers.json</code>) and never sent back to the browser.
      </p>
      {providers && (
        <ul className="allow-list">
          {providers.map((p) => {
            const t = tests[p.name];
            return (
              <li key={p.name} className="provider-row">
                <span>
                  <strong>{p.name}</strong>{" "}
                  <span className="muted small provider-url">
                    {p.base_url}
                    {p.key_set && " · key set"}
                    {p.source !== "settings" && " · set by the container (AMY_" + (p.source === "ollama" ? "OLLAMA_URL" : "PROVIDERS") + ")"}
                    {!p.enabled && " · off"}
                  </span>
                  {t && t !== "testing" && (
                    <span className={`small ${t.ok ? "ok" : "error"}`}>
                      {" "}
                      {t.ok ? `· works, ${t.models} model${t.models === 1 ? "" : "s"}` : `· ${t.error}`}
                    </span>
                  )}
                </span>
                <span className="inline-form">
                  <button className="link small" disabled={t === "testing" || !p.enabled} onClick={() => void test(p.name)}>
                    {t === "testing" ? "Testing…" : "Test"}
                  </button>
                  {p.source === "settings" && (
                    <>
                      <button
                        className="link small"
                        onClick={() => void change(() => api.updateProvider(p.name, { enabled: !p.enabled }))}
                      >
                        {p.enabled ? "Turn off" : "Turn on"}
                      </button>
                      <ChangeKey
                        onSave={(key) => change(() => api.updateProvider(p.name, key ? { api_key: key } : { clear_key: true }))}
                        hasKey={p.key_set}
                      />
                      <button className="link danger small" onClick={() => void change(() => api.removeProvider(p.name))}>
                        Remove
                      </button>
                    </>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {!adding ? (
        <div>
          <button className="secondary" onClick={() => setAdding(true)}>
            Add a provider
          </button>
        </div>
      ) : (
        <form
          className="provider-form"
          onSubmit={(e) => {
            e.preventDefault();
            void add(false);
          }}
        >
          <div className="inline-form">
            <span className="muted small">Start from:</span>
            {PRESETS.map((p) => (
              <button
                key={p.name}
                type="button"
                className="link small"
                onClick={() => {
                  setForm({ ...form, name: p.name, base_url: p.url });
                  setFailed(false);
                }}
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="inline-form">
            <input
              type="text"
              placeholder="name (lowercase, e.g. groq)"
              value={form.name}
              maxLength={32}
              onChange={(e) => setForm({ ...form, name: e.target.value.toLowerCase() })}
              aria-label="Provider name"
            />
            <input
              type="url"
              placeholder="https://host/v1"
              value={form.base_url}
              onChange={(e) => setForm({ ...form, base_url: e.target.value })}
              aria-label="API address"
            />
            <input
              type="password"
              placeholder="API key (if it needs one)"
              autoComplete="off"
              value={form.api_key}
              onChange={(e) => setForm({ ...form, api_key: e.target.value })}
              aria-label="Provider API key"
            />
          </div>
          <div className="inline-form">
            <button className="primary" disabled={!form.name || !form.base_url || form.base_url.includes("<")}>
              Check and add
            </button>
            {failed && (
              <button type="button" className="secondary" onClick={() => void add(true)}>
                Save anyway
              </button>
            )}
            <button
              type="button"
              className="link"
              onClick={() => {
                setAdding(false);
                setFailed(false);
                setError("");
              }}
            >
              Cancel
            </button>
          </div>
          {form.base_url.includes("<") && <p className="muted small">Replace &lt;computer&gt; with its address.</p>}
        </form>
      )}
      {error && <p className="error small">{error}</p>}
    </section>
  );
}

function ChangeKey({ onSave, hasKey }: { onSave: (key: string) => Promise<void>; hasKey: boolean }) {
  const [open, setOpen] = useState(false);
  const [key, setKey] = useState("");
  if (!open)
    return (
      <button className="link small" onClick={() => setOpen(true)}>
        {hasKey ? "Change key" : "Add key"}
      </button>
    );
  return (
    <span className="inline-form">
      <input
        type="password"
        autoComplete="off"
        placeholder={hasKey ? "New key (empty removes it)" : "API key"}
        value={key}
        onChange={(e) => setKey(e.target.value)}
        aria-label="New provider API key"
      />
      <button
        className="secondary small"
        onClick={() =>
          void onSave(key).then(() => {
            setOpen(false);
            setKey("");
          })
        }
      >
        Save
      </button>
      <button className="link small" onClick={() => setOpen(false)}>
        Cancel
      </button>
    </span>
  );
}
