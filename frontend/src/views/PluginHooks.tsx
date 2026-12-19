import { confirmDialog } from "@amy-workspaice/suite/dialog";
import { useEffect, useState } from "react";
import type { Api, Hook, HookFields } from "../api";

/** Settings (admins): plugin hooks that hear about chats and media, or add context before a reply. */
export function PluginHooks({ api }: { api: Api }) {
  const [hooks, setHooks] = useState<Hook[] | null>(null);
  const [events, setEvents] = useState<Record<string, string>>({});
  const [hidden, setHidden] = useState(false);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const [draft, setDraft] = useState<HookFields | null>(null);

  const fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e));

  useEffect(() => {
    api
      .hooks()
      .then((r) => {
        setHooks(r.hooks);
        setEvents(r.events);
      })
      .catch(() => setHidden(true));
  }, [api]);

  if (hidden) return null;

  const replace = (h: Hook) => setHooks((prev) => (prev ?? []).map((x) => (x.id === h.id ? h : x)));

  async function save() {
    if (!draft) return;
    setError("");
    try {
      const h = await api.addHook(draft);
      setHooks((prev) => [...(prev ?? []), h]);
      setDraft(null);
    } catch (e) {
      fail(e);
    }
  }

  return (
    <section className="card setting">
      <div className="setting-head">
        <h2>Plugin hooks</h2>
        {!draft && (
          <button className="secondary" onClick={() => setDraft({ name: "", url: "", kind: "events", events: [], everyone: false })}>
            Add
          </button>
        )}
      </div>
      <p className="muted small">
        Event hooks get a signed POST when something happens here. Context hooks get the message before each reply and can
        answer <code>{'{"context": "..."}'}</code> to tell Amy more. They see chat content, so only admins' chats reach them
        unless you turn on "everyone". Check the <code>X-Amy-Signature</code> header with the secret.
      </p>
      {hooks === null ? (
        <p className="muted small">Loading…</p>
      ) : hooks.length === 0 && !draft ? (
        <p className="muted small">No plugin hooks yet.</p>
      ) : (
        <ul className="connectors">
          {hooks.map((h) => (
            <li key={h.id} className="connector">
              <div className="connector-head">
                <strong>{h.name}</strong>
                <span className="tag">{h.kind === "context" ? "Context" : h.events.join(", ")}</span>
                {!h.enabled && <span className="tag">Off</span>}
                {h.last_error && (
                  <span className="tag warn" title={h.last_error}>
                    Last try failed
                  </span>
                )}
                <span className="connector-actions">
                  <button className="link small" onClick={() => api.testHook(h.id).then((r) => setNote(r.ok ? `${h.name} answered ${r.status}.` : r.error ?? "Failed")).catch(fail)}>
                    Test
                  </button>
                  <button className="link small" onClick={() => api.updateHook(h.id, { enabled: !h.enabled }).then(replace).catch(fail)}>
                    {h.enabled ? "Turn off" : "Turn on"}
                  </button>
                  <button className="link small" onClick={() => api.updateHook(h.id, { everyone: !h.everyone }).then(replace).catch(fail)}>
                    {h.everyone ? "Admins only" : "Everyone"}
                  </button>
                  <button
                    className="link small danger"
                    onClick={async () =>
                      (await confirmDialog({ title: `Remove ${h.name}?`, text: "Its secret goes with it.", ok: "Remove", danger: true })) &&
                      api
                        .deleteHook(h.id)
                        .then(() => setHooks((prev) => (prev ?? []).filter((x) => x.id !== h.id)))
                        .catch(fail)
                    }
                  >
                    Remove
                  </button>
                </span>
              </div>
              <code className="muted small connector-url">{h.url}</code>
              <details className="small">
                <summary className="muted">Secret</summary>
                <code>{h.secret}</code>
              </details>
              {h.last_error && <p className="error small">{h.last_error}</p>}
            </li>
          ))}
        </ul>
      )}
      {draft && (
        <div className="form">
          <input placeholder="Name" value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
          <input placeholder="https://my-plugin/hook" value={draft.url} onChange={(e) => setDraft({ ...draft, url: e.target.value })} />
          <select value={draft.kind} onChange={(e) => setDraft({ ...draft, kind: e.target.value as HookFields["kind"] })}>
            <option value="events">Events</option>
            <option value="context">Context before each reply</option>
          </select>
          {draft.kind === "events" &&
            Object.entries(events).map(([id, label]) => (
              <label key={id} className="small">
                <input
                  type="checkbox"
                  checked={draft.events.includes(id)}
                  onChange={(e) =>
                    setDraft({ ...draft, events: e.target.checked ? [...draft.events, id] : draft.events.filter((x) => x !== id) })
                  }
                />{" "}
                <code>{id}</code> {label}
              </label>
            ))}
          <label className="small">
            <input type="checkbox" checked={draft.everyone} onChange={(e) => setDraft({ ...draft, everyone: e.target.checked })} />{" "}
            Members' chats too
          </label>
          <div>
            <button onClick={save} disabled={!draft.name || !draft.url}>
              Save
            </button>{" "}
            <button className="secondary" onClick={() => setDraft(null)}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {note && <p className="muted small">{note}</p>}
      {error && <p className="error small">{error}</p>}
    </section>
  );
}
