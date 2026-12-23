"""Changing only part of a picture (AMY-163): the API, the OpenAI edits call and Amy's tool."""

import base64
from pathlib import Path

import httpx
import pytest

from tests.test_delegation import AUTH, FakeEngines, chat, install, tool_call
from tests.test_delegation import client as client  # noqa: F401

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"mask"


class FakeInpaint(FakeEngines):
    def __init__(self, inpaint=True, refuse=None):
        super().__init__(supports_image=False, img2img=True)
        self.inpaint = inpaint
        self.refuse = refuse
        self.mask_existed = None

    async def __call__(self, engine, path, payload, timeout=0):
        if path == "/supports_image":
            self.calls.append((path, payload))
            return httpx.Response(
                200, json={"supports_image": False, "img2img": True, "inpaint": self.inpaint}
            )
        if path == "/generate" and (payload.get("mask_image") or payload.get("mask_box")):
            self.calls.append((path, payload))
            if payload.get("mask_image"):
                self.mask_existed = Path(payload["mask_image"]).read_bytes()
            if self.refuse:
                return httpx.Response(422, json={"error": self.refuse})
            return httpx.Response(
                200,
                json={
                    "images": [base64.b64encode(b"\x89PNG out").decode()],
                    "seed": 5,
                    "edited": True,
                    "masked": "inpaint",
                    "width": 1152,
                    "height": 896,
                },
            )
        return await super().__call__(engine, path, payload, timeout)


@pytest.fixture
def inpaint(client):  # noqa: F811
    client.fake = FakeInpaint()
    client.app.state.engines.call = client.fake
    install(client.app, "image", "sdxl-base-1.0")
    up = client.post(
        "/api/images/upload", headers=AUTH, files={"file": ("p.png", PNG_BYTES, "image/png")}
    )
    client.picture = up.json()["id"]
    return client


def _gen(client, **body):
    body = {"model": "image/sdxl-base-1.0", "prompt": "a red door", **body}
    return client.post("/v1/images/generations", headers=AUTH, json=body)


def _last_generate(client):
    return [p for path, p in client.fake.calls if path == "/generate"][-1]


def test_a_box_changes_only_that_part(inpaint):
    r = _gen(inpaint, image_id=inpaint.picture, mask_box=[0, 0, 1, 0.5])
    assert r.status_code == 200, r.text
    assert r.json()["masked"] == "inpaint" and r.json()["edited"]
    sent = _last_generate(inpaint)
    assert sent["mask_box"] == [0, 0, 1, 0.5]
    assert sent["init_image"].endswith(".png") and sent["fit_source"] is True
    listed = inpaint.get("/api/images", headers=AUTH).json()
    made = next(i for i in listed if i["id"] == r.json()["data"][0]["id"])
    assert made["params"]["masked"] == "inpaint"
    assert made["params"]["edited_from"] == inpaint.picture
    assert (made["params"]["width"], made["params"]["height"]) == (1152, 896)


def test_a_painted_mask_reaches_the_engine_and_is_cleaned_up(inpaint):
    mask = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()
    r = _gen(inpaint, image_id=inpaint.picture, mask=mask, strength=0.8)
    assert r.status_code == 200, r.text
    sent = _last_generate(inpaint)
    assert inpaint.fake.mask_existed == PNG_BYTES
    assert sent["strength"] == 0.8
    assert not Path(sent["mask_image"]).exists()


def test_a_mask_needs_the_picture(inpaint):
    r = _gen(inpaint, mask_box=[0, 0, 1, 1])
    assert r.status_code == 400 and "image_id" in r.json()["detail"]


def test_a_mask_must_be_a_png(inpaint):
    bad = base64.b64encode(b"GIF89a....").decode()
    r = _gen(inpaint, image_id=inpaint.picture, mask=bad)
    assert r.status_code == 400 and "PNG" in r.json()["detail"]
    r = _gen(inpaint, image_id=inpaint.picture, mask="not base64!!")
    assert r.status_code == 400


def test_a_backwards_box_is_refused(inpaint):
    r = _gen(inpaint, image_id=inpaint.picture, mask_box=[0.8, 0, 0.2, 1])
    assert r.status_code == 400 and "fractions" in r.json()["detail"]


def test_a_model_that_cannot_inpaint_says_so(inpaint):
    inpaint.fake.inpaint = False
    r = _gen(inpaint, image_id=inpaint.picture, mask_box=[0, 0, 1, 1])
    assert r.status_code == 400 and "can't change just part" in r.json()["detail"]
    assert not [p for path, p in inpaint.fake.calls if path == "/generate"]


def test_the_engine_refusing_is_a_clear_error(inpaint):
    inpaint.fake.refuse = "Nothing is marked: paint over the part of the picture to change."
    r = _gen(inpaint, image_id=inpaint.picture, mask_box=[0, 0, 1, 1])
    assert r.status_code == 400 and "Nothing is marked" in r.json()["detail"]


def test_openai_edits_call(inpaint):
    r = inpaint.post(
        "/v1/images/edits",
        headers=AUTH,
        data={"prompt": "add a cat", "model": "sdxl"},
        files={
            "image": ("room.png", PNG_BYTES, "image/png"),
            "mask": ("mask.png", PNG_BYTES, "image/png"),
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["masked"] == "inpaint" and r.json()["data"][0]["b64_json"]
    assert inpaint.fake.mask_existed == PNG_BYTES


def test_openai_edits_without_a_mask_edits_the_whole_picture(inpaint):
    r = inpaint.post(
        "/v1/images/edits",
        headers=AUTH,
        data={"prompt": "make it nighttime"},
        files={"image": ("room.png", PNG_BYTES, "image/png")},
    )
    assert r.status_code == 200, r.text
    sent = _last_generate(inpaint)
    assert sent.get("mask_box") is None and sent.get("mask_image") is None
    assert sent["init_image"]


def test_amy_changes_only_a_region(inpaint):
    events, _ = chat(
        inpaint,
        [
            tool_call(
                "edit_image",
                {"image_id": inpaint.picture, "instruction": "a stormy sky", "region": "top half"},
            ),
            [{"content": "ok"}],
        ],
    )
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["ok"], result
    assert "Changed only top half" in result["output"]
    sent = _last_generate(inpaint)
    assert sent["mask_box"] == [0, 0, 1, 0.5] and sent["prompt"] == "a stormy sky"


def test_amy_is_told_about_unknown_regions_and_models_that_cannot(inpaint):
    events, _ = chat(
        inpaint,
        [
            tool_call(
                "edit_image",
                {"image_id": inpaint.picture, "instruction": "x", "region": "the background"},
            ),
            [{"content": "ok"}],
        ],
    )
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["ok"] and "aren't supported yet" in result["output"]

    inpaint.fake.inpaint = False
    events, _ = chat(
        inpaint,
        [
            tool_call(
                "edit_image",
                {"image_id": inpaint.picture, "instruction": "x", "region": "center"},
            ),
            [{"content": "ok"}],
        ],
    )
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["ok"] and "can't change just part" in result["output"]


def test_editors_list_says_which_models_can_inpaint(inpaint):
    listed = inpaint.get("/api/images/editors", headers=AUTH).json()
    assert listed and listed[0]["inpaint"] is True and listed[0]["id"].startswith("image/")
    inpaint.fake.inpaint = False
    assert inpaint.get("/api/images/editors", headers=AUTH).json()[0]["inpaint"] is False
