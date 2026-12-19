import { useCallback, useEffect, useState } from "react";
import type { Api, ModelInfo, Persona, PersonaFields } from "../api";

type Props = { api: Api; admin: boolean; models?: ModelInfo[] | null; ttsModel?: string };

const BLANK: PersonaFields = {
  name: "",
  emoji: "",
  instructions: "",
  model: null,
  voice: null,
  memory: true,
  apps: true,
  web: true,
  shared: false,
};

/** Saved assistants to pick per chat: a name, how to act, and optionally a model, a voice and which tools. */
export function PersonasView({ api, admin, models, ttsModel }: Props) {
  const [personas, setPersonas] = useState<Persona[] | null>(null);
  const [editing, setEditing] = useState<string | "new" | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      setPersonas(await api.personas());
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api]);

  useEffect(() => {
    void load();
  }, [load]);

  async function save(id: string | "new", fields: PersonaFields) {
    try {
      if (id === "new") await api.addPersona(fields);
      else await api.updatePersona(id, fields);
      setEditing(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function remove(id: string) {
    try {
      await api.deletePersona(id);
      setEditing(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div className="page personas">
      <h1>Personas</h1>
      <p className="muted small">
        Saved assistants to pick for a chat, next to the model. Give one a name and say how it should act; it can also use
        its own model and voice, and leave out memory, the apps or the web. Yours are only yours
        {admin ? "; share one to give it to everyone" : ""}.
      </p>
      {error && <p className="error">{error}</p>}
      {editing === "new" ? (
        <PersonaForm initial={BLANK} admin={admin} models={models} api={api} ttsModel={ttsModel} onSave={(f) => void save("new", f)} onCancel={() => setEditing(null)} />
      ) : (
        <button className="primary" onClick={() => setEditing("new")}>
          New persona
        </button>
      )}
      <div className="persona-list">
        {personas?.length === 0 && editing !== "new" && <p className="muted">No personas yet. Chats use Amy as she is.</p>}
        {personas?.map((p) =>
          editing === p.id ? (
            <PersonaForm
              key={p.id}
              initial={p}
              admin={admin}
              models={models}
              api={api}
              ttsModel={ttsModel}
              onSave={(f) => void save(p.id, f)}
              onCancel={() => setEditing(null)}
              onDelete={() => void remove(p.id)}
            />
          ) : (
            <div key={p.id} className="card persona">
              <div className="persona-head">
                <span className="persona-emoji">{p.emoji || "✦"}</span>
                <strong>{p.name}</strong>
                {p.shared && <span className="tag">shared</span>}
                {p.model && <span className="tag">{p.model}</span>}
                {!p.memory && <span className="tag">no memory</span>}
                {!p.apps && <span className="tag">no apps</span>}
                {!p.web && <span className="tag">no web</span>}
                {(p.mine && (!p.shared || admin)) && (
                  <button className="link small persona-edit" onClick={() => setEditing(p.id)}>
                    Edit
                  </button>
                )}
              </div>
              {p.instructions && <p className="muted small persona-text">{p.instructions}</p>}
            </div>
          ),
        )}
      </div>
    </div>
  );
}

function PersonaForm({
  initial,
  admin,
  models,
  api,
  ttsModel,
  onSave,
  onCancel,
  onDelete,
}: {
  initial: PersonaFields;
  admin: boolean;
  models?: ModelInfo[] | null;
  api: Api;
  ttsModel?: string;
  onSave: (f: PersonaFields) => void;
  onCancel: () => void;
  onDelete?: () => void;
}) {
  const [f, setF] = useState<PersonaFields>({ ...BLANK, ...initial });
  const [voices, setVoices] = useState<string[]>([]);
  const set = <K extends keyof PersonaFields>(k: K, v: PersonaFields[K]) => setF((x) => ({ ...x, [k]: v }));

  useEffect(() => {
    if (!ttsModel) return;
    api
      .voices(ttsModel)
      .then((v) => setVoices([...v.voices, ...v.custom.map((c) => c.id)]))
      .catch(() => setVoices([]));
  }, [api, ttsModel]);

  return (
    <form
      className="card persona-form"
      onSubmit={(e) => {
        e.preventDefault();
        if (f.name.trim()) onSave({ ...f, name: f.name.trim() });
      }}
    >
      <div className="persona-row">
        <input className="persona-emoji-input" aria-label="Emoji" placeholder="✦" maxLength={8} value={f.emoji} onChange={(e) => set("emoji", e.target.value)} />
        <input autoFocus aria-label="Name" placeholder="Name, e.g. Writing coach" maxLength={60} value={f.name} onChange={(e) => set("name", e.target.value)} />
      </div>
      <textarea
        rows={6}
        aria-label="Instructions"
        placeholder="How it should act, e.g. You're a patient writing coach. Ask one question at a time and never rewrite my text for me."
        value={f.instructions}
        maxLength={8000}
        onChange={(e) => set("instructions", e.target.value)}
      />
      <div className="persona-row">
        <label className="field">
          <span className="muted small">Model</span>
          <select value={f.model ?? ""} onChange={(e) => set("model", e.target.value || null)}>
            <option value="">Whatever the chat uses</option>
            {models?.map((m) => (
              <option key={m.id} value={m.id}>
                {m.id}
              </option>
            ))}
          </select>
        </label>
        {ttsModel && (
          <label className="field">
            <span className="muted small">Voice for reading aloud</span>
            <select value={f.voice ?? ""} onChange={(e) => set("voice", e.target.value || null)}>
              <option value="">Default</option>
              {voices.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <div className="persona-switches">
        <label className="switch">
          <input type="checkbox" checked={f.memory} onChange={(e) => set("memory", e.target.checked)} /> Uses memory
        </label>
        <label className="switch">
          <input type="checkbox" checked={f.apps} onChange={(e) => set("apps", e.target.checked)} /> Uses your apps
        </label>
        <label className="switch">
          <input type="checkbox" checked={f.web} onChange={(e) => set("web", e.target.checked)} /> Uses the web
        </label>
        {admin && (
          <label className="switch">
            <input type="checkbox" checked={f.shared} onChange={(e) => set("shared", e.target.checked)} /> Shared with everyone
          </label>
        )}
      </div>
      <div className="persona-row">
        <button className="primary" disabled={!f.name.trim()}>
          Save
        </button>
        <button type="button" className="link" onClick={onCancel}>
          Cancel
        </button>
        {onDelete && (
          <button type="button" className="link danger persona-delete" onClick={onDelete}>
            Delete
          </button>
        )}
      </div>
    </form>
  );
}
