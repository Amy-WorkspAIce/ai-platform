import { useEffect, useRef, useState } from "react";

/**
 * In-app dialogs instead of the browser's confirm()/prompt() (AMY-82). Call ``confirmDialog`` or
 * ``promptDialog`` from anywhere; ``<DialogHost />`` (rendered once, in App) shows them. Built on
 * <dialog> with showModal(), which traps focus and closes on Esc.
 */
type Request = {
  title: string;
  text?: string;
  ok: string;
  danger: boolean;
  input?: { label: string; value: string; multiline?: boolean; allowEmpty?: boolean };
  done: (value: string | boolean | null) => void;
};

let show: ((r: Request) => void) | null = null;

type ConfirmOptions = { title: string; text?: string; ok?: string; danger?: boolean };

/** Ask a yes/no question. Resolves true for the OK button, false for Cancel or Esc. */
export function confirmDialog({ title, text, ok = "OK", danger = false }: ConfirmOptions): Promise<boolean> {
  return new Promise((resolve) => {
    if (!show) return resolve(false);
    show({ title, text, ok, danger, done: (v) => resolve(v === true) });
  });
}

type PromptOptions = {
  title: string;
  label?: string;
  value?: string;
  ok?: string;
  text?: string;
  multiline?: boolean;
  allowEmpty?: boolean;
};

/**
 * Ask for text (a line, or several with ``multiline``). Resolves the trimmed text, or null if
 * cancelled; an empty answer is null too unless ``allowEmpty``, which resolves "".
 */
export function promptDialog({ title, label = "", value = "", ok = "Save", text, multiline, allowEmpty }: PromptOptions): Promise<string | null> {
  return new Promise((resolve) => {
    if (!show) return resolve(null);
    show({
      title,
      text,
      ok,
      danger: false,
      input: { label, value, multiline, allowEmpty },
      done: (v) => resolve(typeof v === "string" && (v.trim() || allowEmpty) ? v.trim() : null),
    });
  });
}

export function DialogHost() {
  const [queue, setQueue] = useState<Request[]>([]);
  const [value, setValue] = useState("");
  const ref = useRef<HTMLDialogElement>(null);
  const current = queue[0];

  useEffect(() => {
    show = (r) => setQueue((q) => [...q, r]);
    return () => {
      show = null;
    };
  }, []);

  useEffect(() => {
    const el = ref.current;
    if (!el || !current) return;
    setValue(current.input?.value ?? "");
    if (!el.open) el.showModal();
  }, [current]);

  if (!current) return null;

  const finish = (result: string | boolean | null) => {
    current.done(result);
    ref.current?.close();
    setQueue((q) => q.slice(1));
  };

  return (
    <dialog
      ref={ref}
      className="app-dialog"
      aria-labelledby="app-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        finish(current.input ? null : false);
      }}
      onClick={(e) => e.target === e.currentTarget && finish(current.input ? null : false)}
    >
      <form
        method="dialog"
        onSubmit={(e) => {
          e.preventDefault();
          finish(current.input ? value : true);
        }}
      >
        <h2 id="app-dialog-title">{current.title}</h2>
        {current.text && <p className="muted">{current.text}</p>}
        {current.input && (
          <label>
            {current.input.label && <span className="small muted">{current.input.label}</span>}
            {current.input.multiline ? (
              <textarea autoFocus rows={8} value={value} onChange={(e) => setValue(e.target.value)} />
            ) : (
              <input autoFocus value={value} onChange={(e) => setValue(e.target.value)} />
            )}
          </label>
        )}
        <div className="app-dialog-buttons">
          <button type="button" className="secondary" onClick={() => finish(current.input ? null : false)}>
            Cancel
          </button>
          <button
            type="submit"
            className={current.danger ? "danger-button" : "primary"}
            autoFocus={!current.input}
            disabled={!!current.input && !current.input.allowEmpty && !value.trim()}
          >
            {current.ok}
          </button>
        </div>
      </form>
    </dialog>
  );
}
