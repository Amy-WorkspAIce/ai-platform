import { useCallback, useEffect, useRef, useState } from "react";
import { confirmDialog } from "@amy-workspaice/suite/dialog";
import { Icon } from "@amy-workspaice/suite/icons";
import type { Api, Fact, Folder, FolderFile } from "./api";

const ACCEPT = ".txt,.md,.markdown,.csv,.tsv,.json,.yaml,.yml,.toml,.xml,.html,.css,.js,.jsx,.ts,.tsx,.py,.rs,.go,.java,.c,.h,.cpp,.cs,.rb,.php,.sh,.sql,.log,.pdf,.png,.jpg,.jpeg,.webp,.gif";

function size(bytes: number) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function kind(f: FolderFile) {
  if (f.image_id) return "Image";
  if (f.pages) return `PDF, ${f.pages} page${f.pages === 1 ? "" : "s"}`;
  return "Text";
}

/**
 * What a project folder shares with every chat in it (AMY-158): its files, which Amy reads when
 * they help, and the facts learned in its chats about the project, which stay with the folder.
 */
export function FolderPanel({ api, folder, onClose, onError }: { api: Api; folder: Folder; onClose: () => void; onError: (e: unknown) => void }) {
  const [files, setFiles] = useState<FolderFile[] | null>(null);
  const [memory, setMemory] = useState<{ brain: boolean; facts: Fact[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.folderFiles(folder.id).then(setFiles).catch(onError);
    api.folderMemory(folder.id).then(setMemory).catch((e) => {
      setMemory({ brain: false, facts: [] });
      onError(e);
    });
  }, [api, folder.id, onError]);

  useEffect(load, [load]);

  async function add(list: FileList | null) {
    if (!list?.length) return;
    setBusy(true);
    try {
      for (const file of Array.from(list)) await api.addFolderFile(folder.id, file);
    } catch (e) {
      onError(e);
    } finally {
      setBusy(false);
      if (picker.current) picker.current.value = "";
      load();
    }
  }

  async function open(f: FolderFile) {
    try {
      const url = await api.folderFileUrl(folder.id, f.id);
      window.open(url, "_blank", "noopener");
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (e) {
      onError(e);
    }
  }

  async function removeFile(f: FolderFile) {
    if (!(await confirmDialog({ title: `Remove "${f.name}"?`, text: "Chats in this folder won't see it any more.", ok: "Remove", danger: true }))) return;
    api.deleteFolderFile(folder.id, f.id).then(load).catch(onError);
  }

  async function forget(fact: Fact) {
    if (!(await confirmDialog({ title: "Forget this?", text: fact.text, ok: "Forget", danger: true }))) return;
    api.deleteFact(fact.id).then(load).catch(onError);
  }

  return (
    <div className="lightbox" onClick={onClose}>
      <div className="lightbox-body folder-panel" role="dialog" aria-label={`Folder ${folder.name}`} onClick={(e) => e.stopPropagation()}>
        <div className="folder-panel-head">
          <h2>{folder.name}</h2>
          <button type="button" className="icon-button" onClick={onClose} title="Close">
            <Icon name="close" size={16} />
          </button>
        </div>

        <section>
          <h3>Files</h3>
          <p className="muted">Every chat in this folder can use these. Short text files are always in view; Amy reads longer ones and PDFs when they help.</p>
          {files === null ? (
            <p className="muted">Loading…</p>
          ) : files.length === 0 ? (
            <p className="muted">No files yet.</p>
          ) : (
            <ul className="folder-files">
              {files.map((f) => (
                <li key={f.id}>
                  <button type="button" className="link" onClick={() => void open(f)} title="Open">
                    <Icon name={f.image_id ? "image" : f.pages ? "doc" : "note"} size={14} /> {f.name}
                  </button>
                  <span className="muted">{kind(f)} · {size(f.size)}</span>
                  <button type="button" className="icon-button" aria-label={`Remove ${f.name}`} title="Remove" onClick={() => void removeFile(f)}>
                    <Icon name="trash" size={14} />
                  </button>
                </li>
              ))}
            </ul>
          )}
          <input ref={picker} type="file" multiple accept={ACCEPT} hidden onChange={(e) => void add(e.target.files)} />
          <button type="button" disabled={busy} onClick={() => picker.current?.click()}>
            <Icon name="upload" size={14} /> {busy ? "Adding…" : "Add files"}
          </button>
        </section>

        <section>
          <h3>Memory</h3>
          <p className="muted">
            {memory?.brain
              ? "What Brain knows about this project. Things about you in general stay in your general memory."
              : "Facts learned in this folder's chats about the project. They're only recalled here; things about you in general go to your general memory."}
          </p>
          {memory === null ? (
            <p className="muted">Loading…</p>
          ) : memory.facts.length === 0 ? (
            <p className="muted">Nothing learned here yet.</p>
          ) : (
            <ul className="folder-facts">
              {memory.facts.map((fact) => (
                <li key={fact.id}>
                  <span>{fact.text}</span>
                  <button type="button" className="icon-button" aria-label="Forget" title="Forget" onClick={() => void forget(fact)}>
                    <Icon name="trash" size={14} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
