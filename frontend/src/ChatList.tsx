import { confirmDialog, promptDialog } from "@amy-workspaice/suite/dialog";
import { useEffect, useState } from "react";
import type { Api, Conversation, Folder } from "./api";
import { useDrag } from "@amy-workspaice/suite/drag";
import { Icon } from "@amy-workspaice/suite/icons";
import { FolderPanel } from "./FolderPanel";

type Props = {
  api: Api;
  conversations: Conversation[];
  folders: Folder[];
  activeId: string | null;
  onOpen: (id: string) => void;
  onNewChat: (folderId: string | null) => void;
  onChanged: () => void;
  onDeleted: (id: string) => void;
  onError: (e: unknown) => void;
  onOpenRules?: (folderId: string) => void;
};


/**
 * Sidebar chat history (AMY-70): search, pinned chats on top, collapsible project folders (drag
 * chats in and out, each with its own instructions), unfiled chats, and an Archived list.
 */
export function ChatList({ api, conversations, folders, activeId, onOpen, onNewChat, onChanged, onDeleted, onError, onOpenRules }: Props) {
  const [dropTarget, setDropTarget] = useState<string | null>(null);
  const [moving, setMoving] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Conversation[] | null>(null);
  const [archived, setArchived] = useState<Conversation[] | null>(null);
  const [panel, setPanel] = useState<string | null>(null);
  const panelFolder = folders.find((f) => f.id === panel);

  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setResults(null);
      return;
    }
    const timer = setTimeout(() => {
      api.searchConversations(q).then(setResults).catch(onError);
    }, 250);
    return () => clearTimeout(timer);
  }, [query, api, onError]);

  const loadArchived = () => api.archivedConversations().then(setArchived).catch(onError);

  const run = (fn: () => Promise<unknown>) => () =>
    fn()
      .then(onChanged)
      .catch(onError);

  async function newFolder() {
    const name = await promptDialog({ title: "New folder", label: "Name", ok: "Create" });
    if (name) await run(() => api.createFolder(name))();
  }

  async function renameFolder(f: Folder) {
    const name = await promptDialog({ title: "Rename folder", label: "Name", value: f.name, ok: "Rename" });
    if (name && name !== f.name) await run(() => api.updateFolder(f.id, { name }))();
  }

  async function deleteFolder(f: Folder) {
    if (await confirmDialog({ title: `Delete the folder "${f.name}"?`, text: "Its chats are kept.", ok: "Delete", danger: true }))
      await run(() => api.deleteFolder(f.id))();
  }

  async function renameChat(c: Conversation) {
    const title = await promptDialog({ title: "Rename chat", label: "Title", value: c.title, ok: "Rename" });
    if (title && title !== c.title) await run(() => api.renameConversation(c.id, title))();
  }

  async function folderInstructions(f: Folder) {
    const instructions = await promptDialog({
      title: `Instructions for "${f.name}"`,
      text: "Every chat in this folder follows these, e.g. what the project is, who it's for, the tone to use.",
      value: f.instructions ?? "",
      multiline: true,
      allowEmpty: true,
    });
    if (instructions !== null && instructions !== (f.instructions ?? "")) await run(() => api.updateFolder(f.id, { instructions }))();
  }

  async function deleteChat(c: Conversation) {
    if (!(await confirmDialog({ title: `Delete "${c.title}"?`, text: "This can't be undone.", ok: "Delete", danger: true }))) return;
    try {
      await api.deleteConversation(c.id);
      onDeleted(c.id);
      setArchived((prev) => prev && prev.filter((x) => x.id !== c.id));
      onChanged();
    } catch (e) {
      onError(e);
    }
  }

  async function mark(c: Conversation, change: { pinned?: boolean; archived?: boolean }) {
    try {
      await api.markConversation(c.id, change);
      if (change.archived !== undefined && archived !== null) await loadArchived();
      onChanged();
    } catch (e) {
      onError(e);
    }
  }

  async function move(chatId: string, folderId: string | null) {
    setMoving(null);
    const c = conversations.find((x) => x.id === chatId);
    if (!c || (c.folder_id ?? null) === folderId) return;
    await run(() => api.moveConversation(chatId, folderId))();
  }

  const drag = useDrag<string>({
    onMove: (_id, target) => setDropTarget(target ? target.id : null),
    onDrop: (id, target) => {
      setDropTarget(null);
      if (target) void move(id, target.id === "unfiled" ? null : target.id);
    },
    onCancel: () => setDropTarget(null),
  });
  const dropProps = (target: string | null) => ({ "data-drop": target ?? "unfiled" });

  function ChatItem({ c }: { c: Conversation }) {
    return (
      <div
        className={`history-item ${activeId === c.id ? "active" : ""}`}
        {...drag.source(c.id, moving === c.id)}
      >
        {moving === c.id ? (
          <select
            className="move-select"
            autoFocus
            value={c.folder_id ?? ""}
            onChange={(e) => void move(c.id, e.target.value || null)}
            onBlur={() => setMoving(null)}
          >
            <option value="">No folder</option>
            {folders.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name}
              </option>
            ))}
          </select>
        ) : (
          <button className="history-title" title={c.title} onClick={() => onOpen(c.id)}>
            {c.title}
          </button>
        )}
        <span className="history-actions">
          {folders.length > 0 && (
            <button aria-label="Move to folder" title="Move to folder" onClick={() => setMoving(c.id)}>
              <Icon name="move" size={14} />
            </button>
          )}
          <button aria-label={c.pinned ? "Unpin" : "Pin"} title={c.pinned ? "Unpin" : "Pin to the top"} onClick={() => void mark(c, { pinned: !c.pinned })}>
            <Icon name="pin" size={14} />
          </button>
          <button aria-label="Rename" title="Rename" onClick={() => void renameChat(c)}>
            <Icon name="edit" size={14} />
          </button>
          <button aria-label="Archive" title="Archive (find it under Archived)" onClick={() => void mark(c, { archived: true })}>
            <Icon name="archive" size={14} />
          </button>
        </span>
      </div>
    );
  }

  const pinned = conversations.filter((c) => c.pinned);
  const listed = conversations.filter((c) => !c.pinned);
  const unfiled = listed.filter((c) => !c.folder_id || !folders.some((f) => f.id === c.folder_id));

  const searchBox = (
    <div className="history-search">
      <Icon name="search" size={14} />
      <input
        type="search"
        placeholder="Search chats"
        aria-label="Search chats"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => e.key === "Escape" && setQuery("")}
      />
    </div>
  );

  if (query.trim()) {
    return (
      <div className="history">
        {searchBox}
        {results === null ? (
          <p className="folder-empty">Searching…</p>
        ) : results.length === 0 ? (
          <p className="folder-empty">No chats match.</p>
        ) : (
          results.map((c) => (
            <button key={c.id} className={`search-hit ${activeId === c.id ? "active" : ""}`} onClick={() => onOpen(c.id)}>
              <span className="search-title">
                {c.title}
                {c.archived_at ? <span className="muted"> · archived</span> : null}
              </span>
              {c.match && <span className="search-match">{c.match}</span>}
            </button>
          ))
        )}
      </div>
    );
  }

  return (
    <div className="history">
      {searchBox}
      {pinned.length > 0 && (
        <div className="pinned">
          <div className="history-sublabel">Pinned</div>
          {pinned.map((c) => (
            <ChatItem key={c.id} c={c} />
          ))}
        </div>
      )}
      <div className="history-label">
        <span>Chats</span>
        <button className="history-add" title="New folder" onClick={() => void newFolder()}>
          <Icon name="plus" size={14} /> Folder
        </button>
      </div>

      {folders.map((f) => {
        const chats = listed.filter((c) => c.folder_id === f.id);
        return (
          <div key={f.id} className={`folder ${dropTarget === f.id ? "drop" : ""}`} {...dropProps(f.id)}>
            <div className="folder-head">
              <button
                className="folder-toggle"
                aria-expanded={!f.collapsed}
                onClick={run(() => api.updateFolder(f.id, { collapsed: !f.collapsed }))}
              >
                <span className="caret"><Icon name={f.collapsed ? "chevronRight" : "chevronDown"} size={12} /></span>
                <span className="folder-name">{f.name}</span>
                <span className="folder-count">{chats.length}</span>
              </button>
              <span className="history-actions">
                <button aria-label="New chat in folder" title="New chat in this folder" onClick={() => onNewChat(f.id)}>
                  +
                </button>
                {onOpenRules && (
                  <button aria-label="Folder rules" title="Rules for this folder" onClick={() => onOpenRules(f.id)}>
                    <Icon name="rules" size={14} />
                  </button>
                )}
                <button aria-label="Folder files and memory" title="Files and memory shared by this folder's chats" onClick={() => setPanel(f.id)}>
                  <Icon name="attach" size={14} />
                </button>
                <button
                  aria-label="Folder instructions"
                  title={f.instructions ? "Instructions (set)" : "Instructions for every chat in this folder"}
                  className={f.instructions ? "set" : ""}
                  onClick={() => void folderInstructions(f)}
                >
                  <Icon name="note" size={14} />
                </button>
                <button aria-label="Rename folder" title="Rename" onClick={() => void renameFolder(f)}>
                  <Icon name="edit" size={14} />
                </button>
                <button aria-label="Delete folder" title="Delete folder (keeps chats)" onClick={() => void deleteFolder(f)}>
                  <Icon name="close" size={14} />
                </button>
              </span>
            </div>
            {!f.collapsed && (
              <div className="folder-chats">
                {chats.map((c) => (
                  <ChatItem key={c.id} c={c} />
                ))}
                {chats.length === 0 && <p className="folder-empty">Drag chats here</p>}
              </div>
            )}
          </div>
        );
      })}

      <div className={`unfiled ${dropTarget === "unfiled" ? "drop" : ""}`} {...dropProps(null)}>
        {folders.length > 0 && unfiled.length > 0 && <div className="history-sublabel">Not in a folder</div>}
        {unfiled.map((c) => (
          <ChatItem key={c.id} c={c} />
        ))}
      </div>

      <div className="archived">
        <button
          className="history-sublabel archived-toggle"
          aria-expanded={archived !== null}
          onClick={() => (archived === null ? void loadArchived() : setArchived(null))}
        >
          <span className="caret"><Icon name={archived === null ? "chevronRight" : "chevronDown"} size={12} /></span> Archived
        </button>
        {archived !== null &&
          (archived.length === 0 ? (
            <p className="folder-empty">Nothing archived.</p>
          ) : (
            archived.map((c) => (
              <div key={c.id} className={`history-item ${activeId === c.id ? "active" : ""}`}>
                <button className="history-title" title={c.title} onClick={() => onOpen(c.id)}>
                  {c.title}
                </button>
                <span className="history-actions">
                  <button aria-label="Unarchive" title="Back to the chat list" onClick={() => void mark(c, { archived: false })}>
                    <Icon name="archive" size={14} />
                  </button>
                  <button aria-label="Delete" title="Delete for good" onClick={() => void deleteChat(c)}>
                    <Icon name="close" size={14} />
                  </button>
                </span>
              </div>
            ))
          ))}
      </div>
      {panelFolder && <FolderPanel api={api} folder={panelFolder} onClose={() => setPanel(null)} onError={onError} />}
    </div>
  );
}
