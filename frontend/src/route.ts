import type { View } from "./App";

/** Where the app is: one URL per page (AMY-83), so refresh, back/forward and links work. */
export type Route = { view: View; chatId: string | null; scope: string };

const VIEWS: View[] = ["chat", "library", "memory", "personas", "models", "voices", "rules", "settings"];

export function parseRoute(pathname: string): Route {
  const [first = "", second = ""] = pathname.split("/").filter(Boolean).map(decodeURIComponent);
  const view = (VIEWS as string[]).includes(first) ? (first as View) : "chat";
  return {
    view,
    chatId: view === "chat" && second ? second : null,
    scope: view === "rules" && second ? second : "global",
  };
}

export function routePath({ view, chatId, scope }: Route): string {
  if (view === "chat") return chatId ? `/chat/${encodeURIComponent(chatId)}` : "/chat";
  if (view === "rules" && scope !== "global") return `/rules/${encodeURIComponent(scope)}`;
  return `/${view}`;
}

/** Point the address bar at ``route``: a new history entry, or ``replace`` the current one. */
export function showRoute(route: Route, replace = false): void {
  const path = routePath(route);
  if (path === window.location.pathname) return;
  if (replace) history.replaceState(null, "", path);
  else history.pushState(null, "", path);
}
