import type { Api } from "./api";
import { routeAudio } from "./devices";

/**
 * Reading text aloud a few sentences at a time: the first chunk is short so speech starts in
 * a second or two, the next one is made while the current one plays, and text that is still
 * arriving (a streaming reply) is spoken as each sentence completes.
 */

const SENTENCE_END = /[.!?…。！？]["'”’)\]]?(?=\s)/g;
const FIRST = 120;
const REST = 300;
const AHEAD = 2;

/** Rough markdown-to-speech cleanup: drop code blocks (also one still being written) and formatting characters. */
export function speakable(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?```/g, " (code omitted) ")
    .replace(/```[\s\S]*$/, " ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[#>*_|~-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** Where the last complete sentence in ``text`` ends (0 if none has ended yet). */
export function sentencesEnd(text: string): number {
  let end = 0;
  for (const m of text.matchAll(SENTENCE_END)) end = m.index + m[0].length;
  return end;
}

/** ``text`` as chunks of whole sentences: the first up to ``first`` characters, later ones up to ``rest``. */
export function speechChunks(text: string, first = FIRST, rest = REST): string[] {
  const sentences = text.split(/(?<=[.!?…。！？]["'”’)\]]?)\s+/).filter((s) => /\w/.test(s));
  const chunks: string[] = [];
  for (const s of sentences) {
    const last = chunks.length - 1;
    const limit = chunks.length > 1 ? rest : first;
    if (last >= 0 && chunks[last].length + 1 + s.length <= limit) chunks[last] += ` ${s}`;
    else chunks.push(s);
  }
  return chunks;
}

export type SpeechState = "idle" | "loading" | "playing";

type Options = {
  api: Api;
  model: string;
  voice?: string;
  onState?: (state: SpeechState) => void;
  onError?: (message: string) => void;
};

export class SpeechQueue {
  private waiting: string[] = [];
  private ready: Promise<Blob>[] = [];
  private spoken = new Map<string | number, number>();
  private audio: HTMLAudioElement | null = null;
  private finished = false;
  private stopped = false;
  private started = false;
  private opts: Options;

  constructor(opts: Options) {
    this.opts = opts;
  }

  /** Queue text to read; it is split into sentence chunks. */
  add(text: string): void {
    if (this.stopped) return;
    for (const chunk of speechChunks(text.trim(), this.started ? REST : FIRST)) this.queue(chunk);
  }

  /** The whole text of one streaming part so far (markdown); speaks the sentences that are new and complete. */
  feed(key: string | number, markdown: string, done = false): void {
    if (this.stopped) return;
    const text = speakable(markdown);
    const from = this.spoken.get(key) ?? 0;
    const end = done ? text.length : sentencesEnd(text);
    if (end <= from) return;
    this.spoken.set(key, end);
    this.add(text.slice(from, end));
  }

  /** No more text is coming: when the queue empties, the reader goes idle. */
  finish(): void {
    this.finished = true;
    this.settle();
  }

  stop(): void {
    this.stopped = true;
    this.waiting = [];
    this.ready = [];
    this.audio?.pause();
    this.audio = null;
    this.opts.onState?.("idle");
  }

  get active(): boolean {
    return !this.stopped && (!!this.audio || this.ready.length > 0 || this.waiting.length > 0);
  }

  private queue(chunk: string): void {
    const last = this.waiting.length - 1;
    if (last >= 0 && this.waiting[last].length + 1 + chunk.length <= REST) this.waiting[last] += ` ${chunk}`;
    else this.waiting.push(chunk);
    if (!this.started) {
      this.started = true;
      this.opts.onState?.("loading");
    }
    this.fetchAhead();
    if (!this.audio) void this.playNext();
  }

  private fetchAhead(): void {
    while (this.ready.length < AHEAD && this.waiting.length) {
      const text = this.waiting.shift()!;
      const blob = this.opts.api.speak(this.opts.model, text, this.opts.voice);
      blob.catch(() => undefined);
      this.ready.push(blob);
    }
  }

  private async playNext(): Promise<void> {
    const next = this.ready.shift();
    if (!next || this.stopped) {
      this.settle();
      return;
    }
    const placeholder = new Audio();
    this.audio = placeholder;
    this.fetchAhead();
    let url = "";
    try {
      url = URL.createObjectURL(await next);
      if (this.stopped || this.audio !== placeholder) return;
      placeholder.src = url;
      routeAudio(placeholder);
      placeholder.onended = () => {
        URL.revokeObjectURL(url);
        this.audio = null;
        void this.playNext();
      };
      await placeholder.play();
      this.opts.onState?.("playing");
    } catch (e) {
      if (url) URL.revokeObjectURL(url);
      if (this.stopped) return;
      this.opts.onError?.(e instanceof Error ? e.message : String(e));
      this.stop();
    }
  }

  private settle(): void {
    if (this.stopped || this.audio || this.ready.length || this.waiting.length) return;
    if (this.finished || !this.started) this.opts.onState?.("idle");
    else this.opts.onState?.("loading");
  }
}
