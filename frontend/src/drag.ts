/**
 * Drag and drop with pointer events, so it works on phones as well as with a mouse (AMY-84).
 * The browser's own drag and drop doesn't work reliably on touch screens.
 *
 * - **Mouse:** picks up once the pointer moves a few pixels with the button down.
 * - **Touch and pen:** picks up after a long press (about 1/3 s) without moving. Moving first
 *   scrolls the page as usual.
 * - A copy of the item follows the pointer. Places that accept it are marked with
 *   `data-drop="<id>"`, and the one under the pointer gets `data-drop-over`.
 * - Near the edge of anything that scrolls (or the window), it scrolls.
 * - Escape cancels. The click that ends a drag doesn't also open the item.
 *
 * Shared by the apps: the same file is copied into each one (keep them the same).
 *
 *   const drag = useDrag<string>({
 *     onMove: (key, target) => setOver(target?.id ?? null),
 *     onDrop: (key, target) => target && move(key, target.id),
 *   });
 *   <button {...drag.source(t.key)}>...</button>
 *   <div data-drop={day}>...</div>
 */

import { useEffect, useRef, useState } from "react";

export type DropTarget = { id: string; el: HTMLElement; x: number; y: number };

type Options<T> = {
  onStart?: (item: T) => void;
  onMove?: (item: T, target: DropTarget | null) => void;
  onDrop: (item: T, target: DropTarget | null) => void;
  onCancel?: (item: T) => void;
};

const MOUSE_SLOP = 5;
const TOUCH_SLOP = 8;
const LONG_PRESS = 350;
const EDGE = 48;
const MAX_SPEED = 18;

type Session<T> = {
  item: T;
  el: HTMLElement;
  pointerId: number;
  startX: number;
  startY: number;
  x: number;
  y: number;
  offsetX: number;
  offsetY: number;
  active: boolean;
  touch: boolean;
  timer?: number;
  ghost?: HTMLElement;
  over?: HTMLElement | null;
  frame?: number;
};

function scrollers(el: Element | null): HTMLElement[] {
  const out: HTMLElement[] = [];
  for (let n = el as HTMLElement | null; n && n !== document.body; n = n.parentElement) {
    const s = getComputedStyle(n);
    if (
      (/(auto|scroll)/.test(s.overflowY) && n.scrollHeight > n.clientHeight) ||
      (/(auto|scroll)/.test(s.overflowX) && n.scrollWidth > n.clientWidth)
    )
      out.push(n);
  }
  return out;
}

function speed(dist: number): number {
  return dist < EDGE ? Math.ceil(((EDGE - dist) / EDGE) * MAX_SPEED) : 0;
}

/** How far `n` can still scroll: negative means toward the start. */
function room(n: HTMLElement, d: number, axis: "x" | "y"): number {
  if (!d) return 0;
  const pos = axis === "x" ? n.scrollLeft : n.scrollTop;
  const max = axis === "x" ? n.scrollWidth - n.clientWidth : n.scrollHeight - n.clientHeight;
  return d < 0 ? (pos > 0 ? d : 0) : pos < max - 1 ? d : 0;
}

/** Scroll the nearest thing under (x, y) that can still scroll toward the edge the pointer is near. */
function autoScroll(x: number, y: number): void {
  let doneX = false;
  let doneY = false;
  for (const s of scrollers(document.elementFromPoint(x, y))) {
    const r = s.getBoundingClientRect();
    const st = getComputedStyle(s);
    const dx: number = doneX || !/(auto|scroll)/.test(st.overflowX) ? 0 : room(s, speed(x - r.left) ? -speed(x - r.left) : speed(r.right - x), "x");
    const dy: number = doneY || !/(auto|scroll)/.test(st.overflowY) ? 0 : room(s, speed(y - r.top) ? -speed(y - r.top) : speed(r.bottom - y), "y");
    if (dx || dy) s.scrollBy(dx, dy);
    doneX ||= !!dx;
    doneY ||= !!dy;
    if (doneX && doneY) return;
  }
  const dy = doneY ? 0 : speed(y) ? -speed(y) : speed(window.innerHeight - y);
  const dx = doneX ? 0 : speed(x) ? -speed(x) : speed(window.innerWidth - x);
  if (dx || dy) window.scrollBy(dx, dy);
}

export function useDrag<T>(options: Options<T>) {
  const opts = useRef(options);
  opts.current = options;
  const session = useRef<Session<T> | null>(null);
  const [dragging, setDragging] = useState<T | null>(null);

  useEffect(() => () => end(false), []); // eslint-disable-line react-hooks/exhaustive-deps

  function targetAt(x: number, y: number): DropTarget | null {
    const el = document.elementFromPoint(x, y)?.closest<HTMLElement>("[data-drop]");
    return el ? { id: el.dataset.drop ?? "", el, x, y } : null;
  }

  function mark(el: HTMLElement | null) {
    const s = session.current;
    if (!s || s.over === el) return;
    s.over?.removeAttribute("data-drop-over");
    el?.setAttribute("data-drop-over", "");
    s.over = el;
  }

  function begin() {
    const s = session.current;
    if (!s || s.active) return;
    s.active = true;
    const r = s.el.getBoundingClientRect();
    s.offsetX = s.startX - r.left;
    s.offsetY = s.startY - r.top;
    const ghost = s.el.cloneNode(true) as HTMLElement;
    ghost.classList.add("drag-ghost");
    Object.assign(ghost.style, {
      position: "fixed", left: "0", top: "0", width: `${r.width}px`, height: `${r.height}px`,
      margin: "0", pointerEvents: "none", zIndex: "1000", opacity: "0.92",
      transform: `translate(${s.x - s.offsetX}px, ${s.y - s.offsetY}px)`,
    });
    document.body.appendChild(ghost);
    s.ghost = ghost;
    document.documentElement.classList.add("is-dragging");
    if (s.touch) navigator.vibrate?.(15);
    setDragging(s.item);
    opts.current.onStart?.(s.item);
    const tick = () => {
      const cur = session.current;
      if (!cur?.active) return;
      autoScroll(cur.x, cur.y);
      const t = targetAt(cur.x, cur.y); // what's under the pointer changes as things scroll
      mark(t?.el ?? null);
      cur.frame = requestAnimationFrame(tick);
    };
    s.frame = requestAnimationFrame(tick);
  }

  function move(e: PointerEvent) {
    const s = session.current;
    if (!s || e.pointerId !== s.pointerId) return;
    s.x = e.clientX;
    s.y = e.clientY;
    const moved = Math.hypot(s.x - s.startX, s.y - s.startY);
    if (!s.active) {
      if (s.touch) {
        if (moved > TOUCH_SLOP) end(false); // they're scrolling, not dragging
      } else if (moved > MOUSE_SLOP) begin();
      return;
    }
    e.preventDefault();
    if (s.ghost) s.ghost.style.transform = `translate(${s.x - s.offsetX}px, ${s.y - s.offsetY}px)`;
    const t = targetAt(s.x, s.y);
    mark(t?.el ?? null);
    opts.current.onMove?.(s.item, t);
  }

  function up(e: PointerEvent) {
    const s = session.current;
    if (!s || e.pointerId !== s.pointerId) return;
    if (s.active) {
      const t = targetAt(e.clientX, e.clientY);
      // The click that follows letting go shouldn't open the item.
      const swallow = (ev: Event) => {
        ev.stopPropagation();
        ev.preventDefault();
      };
      window.addEventListener("click", swallow, { capture: true, once: true });
      setTimeout(() => window.removeEventListener("click", swallow, { capture: true }), 50);
      const item = s.item;
      end(false);
      opts.current.onDrop(item, t);
    } else end(false);
  }

  function cancel() {
    const s = session.current;
    if (!s) return;
    const item = s.item;
    const was = s.active;
    end(false);
    if (was) opts.current.onCancel?.(item);
  }

  function key(e: KeyboardEvent) {
    if (e.key === "Escape") cancel();
  }

  // While dragging with a finger, stop the page from scrolling under it.
  function touchmove(e: TouchEvent) {
    if (session.current?.active) e.preventDefault();
  }
  function contextmenu(e: Event) {
    if (session.current) e.preventDefault();
  }

  function end(_dropped: boolean) {
    const s = session.current;
    if (!s) return;
    clearTimeout(s.timer);
    if (s.frame) cancelAnimationFrame(s.frame);
    s.ghost?.remove();
    s.over?.removeAttribute("data-drop-over");
    document.documentElement.classList.remove("is-dragging");
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    window.removeEventListener("pointercancel", cancel);
    window.removeEventListener("keydown", key);
    window.removeEventListener("touchmove", touchmove);
    window.removeEventListener("contextmenu", contextmenu);
    session.current = null;
    setDragging(null);
  }

  function source(item: T, disabled = false) {
    return {
      "data-drag": "",
      onPointerDown: (e: React.PointerEvent<HTMLElement>) => {
        if (disabled || e.button !== 0 || session.current) return;
        // Not from inside a text box or a control nested in the item.
        const t = e.target as HTMLElement;
        if (t !== e.currentTarget && t.closest("input, textarea, select, [contenteditable], [data-no-drag]")) return;
        const touch = e.pointerType !== "mouse";
        session.current = {
          item, el: e.currentTarget, pointerId: e.pointerId, startX: e.clientX, startY: e.clientY,
          x: e.clientX, y: e.clientY, offsetX: 0, offsetY: 0, active: false, touch,
        };
        window.addEventListener("pointermove", move, { passive: false });
        window.addEventListener("pointerup", up);
        window.addEventListener("pointercancel", cancel);
        window.addEventListener("keydown", key);
        window.addEventListener("touchmove", touchmove, { passive: false });
        window.addEventListener("contextmenu", contextmenu);
        if (touch) session.current.timer = window.setTimeout(begin, LONG_PRESS);
      },
      // The browser's own drag would fight this one (links and images start it).
      onDragStart: (e: React.DragEvent) => e.preventDefault(),
    };
  }

  return { source, dragging };
}
