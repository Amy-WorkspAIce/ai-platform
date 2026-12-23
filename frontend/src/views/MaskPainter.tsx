import { useEffect, useRef, useState } from "react";
import type { Api, ImageEditor } from "../api";

const MAX_SIDE = 2048;

/** Turn the painted strokes into the mask the engine reads: white where to change, black
 * elsewhere, as a PNG data URL. */
function toMask(strokes: HTMLCanvasElement): string {
  const out = document.createElement("canvas");
  out.width = strokes.width;
  out.height = strokes.height;
  const ctx = out.getContext("2d")!;
  const src = strokes.getContext("2d")!.getImageData(0, 0, strokes.width, strokes.height);
  const img = ctx.createImageData(strokes.width, strokes.height);
  for (let i = 0; i < src.data.length; i += 4) {
    const v = src.data[i + 3] > 0 ? 255 : 0;
    img.data[i] = v;
    img.data[i + 1] = v;
    img.data[i + 2] = v;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return out.toDataURL("image/png");
}

function painted(strokes: HTMLCanvasElement): boolean {
  const data = strokes.getContext("2d")!.getImageData(0, 0, strokes.width, strokes.height).data;
  for (let i = 3; i < data.length; i += 4 * 7) if (data[i] > 0) return true;
  return false;
}

/**
 * Paint over the part of a picture to change, say what should be there, and only that part is
 * redrawn; the rest stays exactly as it was.
 */
export function MaskPainter({
  api,
  imageId,
  src,
  onDone,
  onCancel,
}: {
  api: Api;
  imageId: string;
  src: string;
  onDone: (newId: string) => void;
  onCancel: () => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const last = useRef<{ x: number; y: number } | null>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [brush, setBrush] = useState(6);
  const [erase, setErase] = useState(false);
  const [hasMask, setHasMask] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [editors, setEditors] = useState<ImageEditor[] | null>(null);
  const [model, setModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api.imageEditors().then(
      (list) => {
        setEditors(list);
        setModel(list.find((m) => m.inpaint)?.id ?? "");
      },
      (e) => setError(e instanceof Error ? e.message : String(e)),
    );
  }, [api]);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
      setSize({ w: Math.round(img.naturalWidth * scale), h: Math.round(img.naturalHeight * scale) });
    };
    img.src = src;
  }, [src]);

  function point(e: React.PointerEvent<HTMLCanvasElement>) {
    const c = canvas.current!;
    const r = c.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * c.width, y: ((e.clientY - r.top) / r.height) * c.height };
  }

  function stroke(from: { x: number; y: number }, to: { x: number; y: number }) {
    const c = canvas.current!;
    const ctx = c.getContext("2d")!;
    ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
    ctx.strokeStyle = "rgb(255, 46, 151)";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = (brush / 100) * Math.max(c.width, c.height);
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x + 0.01, to.y);
    ctx.stroke();
  }

  function down(e: React.PointerEvent<HTMLCanvasElement>) {
    if (busy) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = point(e);
    last.current = p;
    stroke(p, p);
  }

  function move(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!last.current) return;
    const p = point(e);
    stroke(last.current, p);
    last.current = p;
  }

  function up() {
    if (!last.current) return;
    last.current = null;
    setHasMask(painted(canvas.current!));
  }

  function clear() {
    const c = canvas.current!;
    c.getContext("2d")!.clearRect(0, 0, c.width, c.height);
    setHasMask(false);
  }

  async function submit() {
    if (!canvas.current || !model || !prompt.trim()) return;
    setBusy(true);
    setError("");
    try {
      const out = await api.generateImage({ model, prompt: prompt.trim(), image_id: imageId, mask: toMask(canvas.current) });
      onDone(out.data[0].id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const capable = editors?.filter((m) => m.inpaint) ?? [];

  return (
    <div className="mask-painter">
      <div className="mask-stage">
        <img src={src} alt="The picture to change" draggable={false} />
        {size && (
          <canvas
            ref={canvas}
            width={size.w}
            height={size.h}
            className={erase ? "erasing" : ""}
            onPointerDown={down}
            onPointerMove={move}
            onPointerUp={up}
            onPointerCancel={up}
            aria-label="Paint over the part to change"
          />
        )}
      </div>
      <div className="lightbox-info mask-controls">
        <p className="muted small">Paint over the part to change. Everything you don't paint stays exactly as it is.</p>
        <div className="row-actions start">
          <div className="segmented" role="group" aria-label="Brush">
            <button className={!erase ? "active" : ""} onClick={() => setErase(false)}>
              Paint
            </button>
            <button className={erase ? "active" : ""} onClick={() => setErase(true)}>
              Erase
            </button>
          </div>
          <label className="mask-brush">
            Brush
            <input type="range" min={1} max={20} value={brush} onChange={(e) => setBrush(Number(e.target.value))} />
          </label>
          <button className="link" onClick={clear} disabled={!hasMask || busy}>
            Clear
          </button>
        </div>
        <input
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void submit();
          }}
          placeholder="What should be there? e.g. a stormy sky"
          aria-label="What should be there"
          disabled={busy}
        />
        {editors && !capable.length && (
          <p className="error small">
            None of your image models can change just part of a picture. Install one from Models (FLUX.2 [klein], SDXL, SD 1.5 or FLUX.1).
          </p>
        )}
        {capable.length > 1 && (
          <label className="mask-model">
            Model
            <select value={model} onChange={(e) => setModel(e.target.value)} disabled={busy}>
              {capable.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
        )}
        {error && <p className="error small">{error}</p>}
        <div className="row-actions start">
          <button className="primary" onClick={() => void submit()} disabled={!hasMask || !prompt.trim() || !model || busy}>
            {busy ? "Changing… (can take a minute)" : "Change this part"}
          </button>
          <button className="link" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
