"""The image engine's inpainting, without diffusers or a GPU: masks, paste-back, and which
pipeline a masked edit goes through."""

import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

import app.engines  # noqa: E402

sys.path.insert(0, str(Path(app.engines.__file__).parent))
import image_worker  # noqa: E402


def _png(img, path: Path) -> str:
    img.save(path, format="PNG")
    return str(path)


def test_light_pixels_mark_the_area(tmp_path):
    m = Image.new("L", (100, 50), 0)
    m.paste(255, (0, 0, 50, 50))
    mask = image_worker.make_mask({"mask_image": _png(m, tmp_path / "m.png")}, (200, 100))
    assert mask.size == (200, 100)
    assert mask.getpixel((10, 10)) == 255 and mask.getpixel((190, 90)) == 0


def test_transparent_pixels_mark_the_area_openai_style(tmp_path):
    m = Image.new("RGBA", (64, 64), (255, 255, 255, 255))
    m.paste((0, 0, 0, 0), (0, 0, 32, 64))
    mask = image_worker.make_mask({"mask_image": _png(m, tmp_path / "m.png")}, (64, 64))
    assert mask.getpixel((5, 5)) == 255 and mask.getpixel((60, 5)) == 0


def test_an_opaque_rgba_mask_reads_by_brightness(tmp_path):
    m = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
    m.paste((255, 255, 255, 255), (32, 0, 64, 64))
    mask = image_worker.make_mask({"mask_image": _png(m, tmp_path / "m.png")}, (64, 64))
    assert mask.getpixel((5, 5)) == 0 and mask.getpixel((60, 5)) == 255


def test_a_box_marks_a_fraction_of_the_picture():
    mask = image_worker.make_mask({"mask_box": [0, 0, 1, 0.5]}, (100, 80))
    assert mask.getpixel((50, 10)) == 255 and mask.getpixel((50, 70)) == 0


def test_an_empty_mask_is_refused(tmp_path):
    blank = _png(Image.new("L", (10, 10), 0), tmp_path / "m.png")
    with pytest.raises(image_worker.MaskError):
        image_worker.make_mask({"mask_image": blank}, (10, 10))
    with pytest.raises(image_worker.MaskError):
        image_worker.make_mask({"mask_box": [0.5, 0.5, 0.5, 0.9]}, (10, 10))


def test_paste_back_keeps_the_unmarked_area_exact():
    original = Image.new("RGB", (256, 256), (10, 120, 200))
    made = Image.new("RGB", (256, 256), (250, 20, 20))
    mask = Image.new("L", (256, 256), 0)
    mask.paste(255, (96, 96, 160, 160))
    out = image_worker.keep_unmarked(original, made, mask)
    assert out.getpixel((5, 5)) == (10, 120, 200)
    assert out.getpixel((250, 250)) == (10, 120, 200)
    assert out.getpixel((128, 128)) == (250, 20, 20)


class _Pipe:
    """Stands in for a diffusers pipeline: records the call, returns a red picture."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, width, height, image=None, mask_image=None, strength=None):
        self.calls.append({"image": image, "mask_image": mask_image, "strength": strength})
        return SimpleNamespace(images=[Image.new("RGB", (width, height), (255, 0, 0))])

    def set_progress_bar_config(self, **_):
        pass


class _EditOnly:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, width, height, image=None):
        self.calls.append({"image": image})
        return SimpleNamespace(images=[Image.new("RGB", (width, height), (255, 0, 0))])


class _TextOnly:
    def __call__(self, prompt, width, height):
        raise AssertionError("should not run")


def _run(monkeypatch, tmp_path, pipe, **extra):
    monkeypatch.setattr(image_worker, "_load", lambda *_: pipe)
    monkeypatch.setattr(
        image_worker,
        "_call_args",
        lambda p, body, cfg, seed: {"prompt": body["prompt"], "width": 64, "height": 64},
    )
    monkeypatch.setattr(image_worker, "_inpaint_family", lambda name: None)
    picture = _png(Image.new("RGB", (64, 64), (0, 0, 255)), tmp_path / "in.png")
    body = {"config": {}, "model_dir": "x", "prompt": "a red patch", "width": 64, "height": 64}
    body |= {"init_image": picture, **extra}
    status, _, raw = image_worker.generate(body)
    return status, json.loads(raw)


def _decode(b64: str):
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def test_an_inpainting_pipeline_gets_the_mask(monkeypatch, tmp_path):
    pipe = _Pipe()
    status, out = _run(monkeypatch, tmp_path, pipe, mask_box=[0, 0, 0.5, 1])
    assert status == 200 and out["masked"] == "inpaint" and out["edited"]
    assert pipe.calls[0]["mask_image"] is not None and pipe.calls[0]["strength"] == 0.99
    img = _decode(out["images"][0])
    assert img.getpixel((60, 30)) == (0, 0, 255)
    assert img.getpixel((5, 30)) == (255, 0, 0)


def test_an_editing_model_edits_then_keeps_only_the_marked_part(monkeypatch, tmp_path):
    pipe = _EditOnly()
    status, out = _run(monkeypatch, tmp_path, pipe, mask_box=[0.5, 0, 1, 1])
    assert status == 200 and out["masked"] == "edit"
    img = _decode(out["images"][0])
    assert img.getpixel((2, 30)) == (0, 0, 255)
    assert img.getpixel((62, 30)) == (255, 0, 0)


def test_a_model_that_cannot_says_so(monkeypatch, tmp_path):
    status, out = _run(monkeypatch, tmp_path, _TextOnly(), mask_box=[0, 0, 1, 1])
    assert status == 422 and "part of a picture" in out["error"]


def test_an_empty_mask_is_a_clear_error(monkeypatch, tmp_path):
    blank = _png(Image.new("L", (64, 64), 0), tmp_path / "blank.png")
    status, out = _run(monkeypatch, tmp_path, _Pipe(), mask_image=blank)
    assert status == 422 and "Nothing is marked" in out["error"]


def test_an_edit_keeps_the_source_shape(tmp_path):
    src = _png(Image.new("RGB", (1200, 800)), tmp_path / "wide.png")
    body = {"init_image": src, "fit_source": True, "width": 1024, "height": 1024}
    out = image_worker.fit_to_source(body)
    assert out["width"] > out["height"]
    assert out["width"] % 64 == 0 and out["height"] % 64 == 0
    assert abs(out["width"] / out["height"] - 1.5) < 0.1
    assert image_worker.fit_to_source({**body, "fit_source": False}) == {
        **body,
        "fit_source": False,
    }
