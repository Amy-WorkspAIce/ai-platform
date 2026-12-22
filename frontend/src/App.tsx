import { useCallback, useEffect, useMemo, useState } from "react";
import { Api, AuthError, getApiKey, setApiKey, type Conversation, type Folder, type ModelInfo } from "./api";
import { useSuiteTheme } from "@amy-workspaice/suite/theme";
import { ChatList } from "./ChatList";
import { Icon } from "@amy-workspaice/suite/icons";
import { loadModelTable } from "./modelTable";
import { ChatView } from "./views/ChatView";
import { LibraryView } from "./views/LibraryView";
import { MemoryView } from "./views/MemoryView";
import { ModelsView } from "./views/ModelsView";
import { SettingsView } from "./views/SettingsView";
import { VoicesView } from "./views/VoicesView";
import { RulesView } from "./views/RulesView";
import { PersonasView } from "./views/PersonasView";
import { parseRoute, showRoute } from "./route";
import { DialogHost } from "@amy-workspaice/suite/dialog";

export type View = "chat" | "library" | "memory" | "personas" | "models" | "voices" | "rules" | "settings";

const MEMBER_VIEWS: View[] = ["chat", "library", "memory", "personas"];
const ADMIN_VIEWS: View[] = [...MEMBER_VIEWS, "models", "voices", "rules", "settings"];

export function App({ signInError = "" }: { signInError?: string }) {
  const [key, setKey] = useState(getApiKey);
  const api = useMemo(() => new Api(key), [key]);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [folders, setFolders] = useState<Folder[]>([]);
  const [error, setError] = useState(signInError);
  const [me, setMe] = useState<{ username: string; admin: boolean } | null>(null);
  const [start] = useState(() => parseRoute(window.location.pathname));
  const [view, setView] = useState<View>(start.view);
  const [rulesScope, setRulesScope] = useState(start.scope);
  const [chat, setChat] = useState<{ key: number; id: string | null; folderId: string | null }>({
    key: 0,
    id: start.chatId,
    folderId: null,
  });
  const [menuOpen, setMenuOpen] = useState(false);
  const [version, setVersion] = useState("");

  useEffect(() => {
    showRoute(start, true);
    const onPop = () => {
      const r = parseRoute(window.location.pathname);
      setView(r.view);
      setRulesScope(r.scope);
      if (r.view === "chat") setChat((c) => (c.id === r.chatId ? c : { key: c.key + 1, id: r.chatId, folderId: null }));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [start]);

  useEffect(() => {
    fetch("/health")
      .then((r) => r.json())
      .then((h) => setVersion(h.version ?? ""))
      .catch(() => {});
  }, []);

  const logout = useCallback(() => {
    void api.signOut();
    setApiKey("");
    setMe(null);
    setKey("");
    setModels(null);
  }, [api]);

  const handleError = useCallback(
    (e: unknown) => {
      if (e instanceof AuthError) logout();
      setError(e instanceof Error ? e.message : String(e));
    },
    [logout],
  );

  useEffect(() => {
    if (!key) return;
    api
      .whoAmI()
      .then((s) => setMe(s.me))
      .catch(() => undefined);
  }, [key, api]);
  const admin = !me || me.admin;
  const views: View[] = admin ? ADMIN_VIEWS : MEMBER_VIEWS;

  useEffect(() => {
    if (me && !me.admin && !MEMBER_VIEWS.includes(view)) {
      setView("chat");
      showRoute({ view: "chat", chatId: null, scope: "global" }, true);
    }
  }, [me, view]);

  const refreshModels = useCallback(async () => {
    try {
      setModels(await api.listModels());
      setError("");
    } catch (e) {
      handleError(e);
    }
  }, [api, handleError]);

  const refreshConversations = useCallback(async () => {
    try {
      const [c, f] = await Promise.all([api.conversations(), api.folders()]);
      setConversations(c);
      setFolders(f);
    } catch (e) {
      handleError(e);
    }
  }, [api, handleError]);

  useEffect(() => {
    if (!key) return;
    void refreshModels();
    void refreshConversations();
    loadModelTable(api).catch(() => undefined);
  }, [key, api, refreshModels, refreshConversations]);

  if (!key) {
    return (
      <KeyPrompt
        error={error}
        onSubmit={(k) => {
          setApiKey(k);
          setKey(k);
        }}
      />
    );
  }

  const go = (v: View) => {
    setView(v);
    setMenuOpen(false);
    showRoute({ view: v, chatId: v === "chat" ? chat.id : null, scope: rulesScope });
  };
  const openRules = (scope: string) => {
    setRulesScope(scope);
    setView("rules");
    setMenuOpen(false);
    showRoute({ view: "rules", chatId: null, scope });
  };
  const openChat = (id: string | null, folderId: string | null = null) => {
    setChat((c) => ({ key: c.key + 1, id, folderId }));
    setView("chat");
    setMenuOpen(false);
    showRoute({ view: "chat", chatId: id, scope: "global" });
  };

  const byCapability = (cap: ModelInfo["capability"]) =>
    models?.filter((m) => m.capability === cap) ?? null;

  return (
    <div className="shell">
      <aside className={`sidebar ${menuOpen ? "open" : ""}`}>
        <div className="brand">
          <Logo />
          {version && (
            <span className="version" title={`AI Platform ${version}`}>
              v{version}
            </span>
          )}
        </div>
        <button className="new-chat" onClick={() => openChat(null)}>
          <Icon name="plus" size={14} /> New chat
        </button>
        <nav>
          {views.map((v) => (
            <button key={v} className={view === v ? "active" : ""} onClick={() => go(v)}>
              {v[0].toUpperCase() + v.slice(1)}
            </button>
          ))}
        </nav>
        <ChatList
          api={api}
          conversations={conversations}
          folders={folders}
          activeId={view === "chat" ? chat.id : null}
          onOpen={(id) => openChat(id)}
          onNewChat={(folderId) => openChat(null, folderId)}
          onChanged={refreshConversations}
          onDeleted={(id) => chat.id === id && openChat(null)}
          onError={handleError}
          onOpenRules={admin ? (folderId) => openRules(`folder:${folderId}`) : undefined}
        />
        {me && (
          <div className="signed-in">
            <span title={me.admin ? "Admin" : "Member"}>{me.username}</span>
            <button className="link small" onClick={logout}>
              Sign out
            </button>
          </div>
        )}
      </aside>
      {menuOpen && <div className="scrim" onClick={() => setMenuOpen(false)} />}
      <DialogHost />
      <div className="main">
        <button className="menu-toggle" aria-label="Menu" onClick={() => setMenuOpen((o) => !o)}>
          <Icon name="menu" size={20} />
        </button>
        {error && (
          <p className="error banner" onClick={() => setError("")}>
            {error}
          </p>
        )}
        {view === "chat" && (
          <ChatView
            key={chat.key}
            api={api}
            conversationId={chat.id}
            folderId={chat.folderId}
            folderName={folders.find((f) => f.id === chat.folderId)?.name}
            onOpenMemory={() => go("memory")}
            models={byCapability("chat")}
            sttModel={byCapability("transcription")?.[0]?.id}
            ttsModel={byCapability("speech")?.length ? "auto" : undefined}
            onSaved={(id) => {
              setChat((c) => ({ ...c, id }));
              showRoute({ view: "chat", chatId: id, scope: "global" }, true);
              void refreshConversations();
            }}
            onOpenChat={(id) => {
              openChat(id);
              void refreshConversations();
            }}
            onBrowseModels={admin ? () => go("models") : undefined}
            onOpenRules={admin ? openRules : undefined}
            canUseAgent={admin}
          />
        )}
        {view === "rules" && <RulesView key={rulesScope} api={api} folders={folders} initialScope={rulesScope} />}
        {view === "library" && <LibraryView api={api} onNewChat={() => openChat(null)} />}
        {view === "memory" && <MemoryView api={api} onOpenChat={(id) => openChat(id)} />}
        {view === "personas" && (
          <PersonasView
            api={api}
            admin={admin}
            models={byCapability("chat")}
            ttsModel={byCapability("speech")?.length ? "auto" : undefined}
          />
        )}
        {view === "settings" && <SettingsView api={api} onChanged={() => void refreshModels()} onSignOut={logout} onOpenVoices={() => go("voices")} />}
        {view === "voices" && <VoicesView api={api} onBrowseModels={() => go("models")} />}
        {view === "models" && (
          <ModelsView
            api={api}
            onModelsChanged={refreshModels}
            onUseModel={() => openChat(null)}
            onOpenSettings={() => go("settings")}
          />
        )}
      </div>
    </div>
  );
}

function KeyPrompt({ error, onSubmit }: { error: string; onSubmit: (key: string) => void }) {
  const [value, setValue] = useState("");
  return (
    <form
      className="key-prompt"
      onSubmit={(e) => {
        e.preventDefault();
        if (value.trim()) onSubmit(value.trim());
      }}
    >
      <div className="brand big">
        <Logo />
        <p className="readout">AI Platform</p>
      </div>
      <p className="muted">
        Installed from the Amy-WorkspAIce hub? Use its <strong>Open</strong> button and you're signed in automatically. Otherwise
        enter your API key: it's printed in the container logs on first start and saved to <code>/data/secrets/api_key</code>.
      </p>
      <input
        type="password"
        autoFocus
        placeholder="amy-..."
        value={value}
        onChange={(e) => setValue(e.target.value)}
      />
      <button type="submit" className="primary">
        Continue
      </button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}

/** The brand lockup; the light-ground version shows in the light theme. */
function Logo() {
  const suite = useSuiteTheme();
  if (suite?.brand.logo || suite?.brand.name) {
    return (
      <span className="brand-custom">
        {suite.brand.logo && <img className="brand-logo custom" src={suite.brand.logo} alt={suite.brand.name ?? "Logo"} />}
        {suite.brand.name && !suite.brand.logo && <span className="brand-name">{suite.brand.name}</span>}
      </span>
    );
  }
  return (
    <>
      <img className="brand-logo on-dark" src="/brand/amy-workspaice-lockup.svg" alt="Amy-WorkspAIce" />
      <img className="brand-logo on-light" src="/brand/amy-workspaice-lockup-light.svg" alt="Amy-WorkspAIce" />
    </>
  );
}
